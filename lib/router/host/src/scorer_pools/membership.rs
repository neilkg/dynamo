// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use dynamo_runtime::component::Client;
use dynamo_runtime::config::env_is_truthy;
use dynamo_runtime::config::environment_names::llm::DYN_SGLANG_SCORER_DISCOVERY;
use dynamo_runtime::discovery::{Discovery, DiscoveryEvent, DiscoveryInstanceId, DiscoveryQuery};
use dynamo_runtime::traits::DistributedRuntimeProvider;
use futures::StreamExt;
use tokio::sync::watch;

use super::{Pools, configured_pools};

#[derive(Default)]
pub(super) struct Active {
    pub by_model: HashMap<String, Vec<String>>,
    pub instances: HashMap<String, String>,
}

impl Active {
    fn from_registrations(pools: &Pools, registered: &HashSet<DiscoveryInstanceId>) -> Self {
        let mut ready = HashMap::new();
        for id in registered {
            let DiscoveryInstanceId::Endpoint(id) = id else {
                continue;
            };
            let Some((owner, instance)) = id.endpoint.split_once('_') else {
                continue;
            };
            if !pools.origins.contains_key(owner)
                || instance.len() != 32
                || !instance
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            {
                continue;
            }
            // During a conflicting rollout neither incarnation can safely own new requests.
            ready
                .entry(owner)
                .and_modify(|slot| {
                    if *slot != Some(instance) {
                        *slot = None;
                    }
                })
                .or_insert(Some(instance));
        }
        let instances: HashMap<_, _> = ready
            .into_iter()
            .filter_map(|(owner, id)| Some((owner.to_owned(), id?.to_owned())))
            .collect();
        let by_model = pools
            .by_model
            .iter()
            .map(|(model, owners)| {
                (
                    model.clone(),
                    owners
                        .iter()
                        .filter(|o| instances.contains_key(*o))
                        .cloned()
                        .collect(),
                )
            })
            .collect();
        Self {
            by_model,
            instances,
        }
    }
}

#[derive(Clone)]
pub struct Membership(watch::Receiver<Active>);

impl Membership {
    pub fn configured(client: &Client) -> Result<Option<Self>> {
        if !env_is_truthy(DYN_SGLANG_SCORER_DISCOVERY) {
            return Ok(None);
        }
        let pools = configured_pools()?;
        anyhow::ensure!(
            !pools.by_model.is_empty(),
            "{DYN_SGLANG_SCORER_DISCOVERY} requires configured scorer pools"
        );
        let query = DiscoveryQuery::ComponentEndpoints {
            namespace: client.endpoint.id().namespace,
            component: "scorers".to_owned(),
        };
        let (tx, rx) = watch::channel(Active::default());
        tokio::spawn(Self::watch(
            pools,
            client.endpoint.drt().discovery(),
            query,
            tx,
        ));
        Ok(Some(Self(rx)))
    }

    pub(super) fn active(&self) -> watch::Ref<'_, Active> {
        self.0.borrow()
    }

    async fn watch(
        pools: &'static Pools,
        discovery: Arc<dyn Discovery>,
        query: DiscoveryQuery,
        tx: watch::Sender<Active>,
    ) {
        let run = async {
            loop {
                let result: Result<()> = async {
                    let mut stream = discovery.list_and_watch(query.clone(), None).await?;
                    let mut registered = HashSet::new();
                    let mut initialized = false;
                    while let Some(event) = stream.next().await {
                        match event? {
                            DiscoveryEvent::Resync(all) => {
                                registered = all.into_iter().map(|r| r.id()).collect();
                                initialized = true;
                            }
                            DiscoveryEvent::Added(item) => {
                                registered.insert(item.id());
                            }
                            DiscoveryEvent::Removed(id) => {
                                registered.remove(&id);
                            }
                            DiscoveryEvent::ModelTaintsUpdated(_) => continue,
                        }
                        if initialized {
                            tx.send_replace(Active::from_registrations(pools, &registered));
                        }
                    }
                    anyhow::bail!("scorer membership stream closed")
                }
                .await;
                tracing::warn!(
                    ?result,
                    "Refreshing scorer discovery; pausing new scorer assignments"
                );
                tx.send_replace(Active::default());
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        };
        tokio::select! { _ = tx.closed() => (), _ = run => () }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::worker::preprocessor::{PreprocessedRequest, RoutingHints};
    use dynamo_runtime::component::TransportType;
    use dynamo_runtime::discovery::{DiscoverySpec, MockDiscovery, SharedMockRegistry};

    #[tokio::test]
    async fn registration_enables_new_work_and_drain_preserves_reads() {
        let pools = Box::leak(Box::new(
            Pools::parse(Some(r#"{"beam":["10.0.0.7:8001"]}"#), None).unwrap(),
        ));
        let owner = pools.by_model["beam"][0].clone();
        let discovery = Arc::new(MockDiscovery::new(None, SharedMockRegistry::new()));
        let query = DiscoveryQuery::ComponentEndpoints {
            namespace: "ns".into(),
            component: "scorers".into(),
        };
        let (tx, mut rx) = watch::channel(Active::default());
        let membership = Membership(rx.clone());
        let task = tokio::spawn(Membership::watch(pools, discovery.clone(), query, tx));
        let register = |owner: &str, epoch: &str| {
            discovery.register(DiscoverySpec::Endpoint {
                namespace: "ns".into(),
                component: "scorers".into(),
                endpoint: format!("{owner}_{epoch}"),
                transport: TransportType::Tcp("127.0.0.1:8000".into()),
                device_type: None,
                request_plane_codec: None,
            })
        };
        let admit = |model, salt: &str| {
            let mut req = PreprocessedRequest::builder()
                .model("beam".into())
                .token_ids(vec![1])
                .sampling_options(Default::default())
                .stop_conditions(Default::default())
                .output_options(Default::default())
                .routing(Some(RoutingHints {
                    cache_namespace: Some(salt.into()),
                    ..Default::default()
                }))
                .build()
                .unwrap();
            pools.admit_with_membership(model, &mut req, Some("session"), Some(&membership));
            req
        };
        let assert_unscored = || {
            let req = admit("beam", "a");
            let assignment = req.scorer_assignment.unwrap();
            assert_eq!(assignment.owner, "unscored");
            assert_eq!(assignment.cache_salt.as_deref(), Some("a"));
            assert_eq!(
                req.routing.unwrap().cache_namespace.as_deref(),
                Some("sglang-scorer-v1:unscored:a")
            );
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            rx.changed().await.unwrap();
            assert_unscored();
            assert!(admit("other", "a").scorer_assignment.is_none());
            let old = "00000000000000000000000000000001";
            let new = "00000000000000000000000000000002";
            register("untrusted", old).await.unwrap();
            rx.changed().await.unwrap();
            assert_unscored();
            let registration = register(&owner, old).await.unwrap();
            rx.changed().await.unwrap();
            let assigned = admit("beam", "a");
            let salt = assigned.routing.unwrap().cache_namespace.unwrap();
            assert_eq!(
                salt,
                format!("sglang-scorer-v1:{owner}:scorer-instance-v1:{old}:a")
            );
            assert_ne!(
                admit("beam", "b").routing.unwrap().cache_namespace,
                Some(salt.clone())
            );
            register(&owner, new).await.unwrap();
            rx.changed().await.unwrap();
            assert_unscored(); // Conflicting live incarnations.
            discovery.unregister(registration).await.unwrap();
            rx.changed().await.unwrap();
            assert_ne!(
                admit("beam", "a").routing.unwrap().cache_namespace,
                Some(salt)
            );
            assert_eq!(assigned.scorer_assignment.unwrap().owner, owner);
            assert!(pools.origins().contains_key(&owner));
        })
        .await
        .unwrap();
        drop(rx);
        drop(membership);
        task.await.unwrap();
    }
}
