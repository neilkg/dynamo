# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advertise a running SGLang scorer until withdrawn or its instance changes."""

import argparse
import asyncio
import logging
import os
import signal
from uuid import UUID

import aiohttp
from sglang_activation_monitor_sidecar.routing import owner_id_from_address

from dynamo.runtime import DistributedRuntime, dynamo_worker


@dynamo_worker()
async def register(runtime: DistributedRuntime, address: str) -> None:
    owner = owner_id_from_address(address)
    namespace = os.environ.get("DYN_NAMESPACE", "dynamo")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client:

        async def instance_id() -> str:
            async with client.get(
                f"http://{address}/health", allow_redirects=False
            ) as response:
                response.raise_for_status()
                return UUID((await response.json())["scorer_instance_id"]).hex

        instance = await instance_id()
        endpoint = runtime.endpoint(f"{namespace}.scorers.{owner}_{instance}")

        async def status(_request):
            yield {"scorer_instance_id": instance}

        async def monitor():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=2)
                except TimeoutError:
                    if await instance_id() != instance:
                        raise RuntimeError("Scorer instance changed")

        serving = asyncio.ensure_future(endpoint.serve_endpoint(status))
        watching = asyncio.create_task(monitor())
        try:
            done, _ = await asyncio.wait(
                (serving, watching), return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                task.result()
        finally:
            stop.set()
            try:
                await endpoint.unregister_endpoint_instance()
            finally:
                runtime.shutdown()
                watching.cancel()
                await asyncio.gather(serving, watching, return_exceptions=True)
            logging.info("Withdrew scorer %s (instance %s)", address, instance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-http", required=True, help="Advertised scorer IP:HTTP-port"
    )
    asyncio.run(register(parser.parse_args().score_http))
