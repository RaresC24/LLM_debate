import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from arena.config.settings import get_settings

config = context.config
# The URL comes from the app settings (.env); "%" is doubled for configparser.
config.set_main_option(
    "sqlalchemy.url",
    get_settings().database.connection_string.get_secret_value().replace("%", "%%"),
)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Migrations are hand-written SQL: without metadata, --autogenerate finds nothing.
target_metadata = None


def run_migrations_offline() -> None:
    """Print the migrations as SQL (`alembic upgrade head --sql`), no database used."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_on_connection(connection: Connection) -> None:
    """Run the pending migrations on one connection, in one transaction."""
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Run the pending migrations against the database, through the async driver."""
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(run_migrations_on_connection)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
