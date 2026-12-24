from redis.asyncio import Redis

from app.core.config import get_settings


settings = get_settings()


redis_client = Redis.from_url(
    settings.redis_url,
    decode_responses=True,
    socket_connect_timeout=3,
    socket_timeout=3,
)


async def get_redis() -> Redis:

    return redis_client