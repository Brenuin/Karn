import asyncio
import agent

if __name__ == "__main__":
    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        pass
