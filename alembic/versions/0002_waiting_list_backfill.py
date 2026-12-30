"""Add replaces_visit_id to visits and waiting_list_outreach_attempts table."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_waiting_list_backfill"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "visits",
        sa.Column(
            "replaces_visit_id",
            sa.String(length=64),
            sa.ForeignKey("visits.visit_id", ondelete="SET NULL"),
            nullable=True,
            unique=True,
        ),
    )

    op.create_table(
        "waiting_list_outreach_attempts",
        sa.Column("attempt_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "original_visit_id",
            sa.String(length=64),
            sa.ForeignKey("visits.visit_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "customer_id",
            sa.String(length=64),
            sa.ForeignKey("customers.customer_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("queue_position", sa.Integer(), nullable=False),
        sa.Column("call_id", sa.String(length=64), nullable=True),
        sa.Column("outcome", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column(
            "replacement_visit_id",
            sa.String(length=64),
            sa.ForeignKey("visits.visit_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "original_visit_id",
            "customer_id",
            name="uq_outreach_visit_customer",
        ),
    )


def downgrade() -> None:
    op.drop_table("waiting_list_outreach_attempts")
    op.drop_column("visits", "replaces_visit_id")
