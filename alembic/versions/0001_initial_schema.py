"""Initial PostgreSQL schema for RepairFlow AI Level 6."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS btree_gist;")

    op.create_table(
        "customers",
        sa.Column("customer_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("phone", sa.String(length=20), nullable=False),
        sa.Column("preferred_call_window", sa.String(length=32), nullable=True),
        sa.Column("voice_call_opt_out", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("address", sa.String(length=500), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "technicians",
        sa.Column("technician_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("skills", sa.JSON(), nullable=False),
        sa.Column("base_address", sa.String(length=500), nullable=False),
        sa.Column("base_latitude", sa.Float(), nullable=False),
        sa.Column("base_longitude", sa.Float(), nullable=False),
        sa.Column("working_hours", sa.JSON(), nullable=False),
        sa.Column("available_slots", sa.JSON(), nullable=False),
    )

    op.create_table(
        "visits",
        sa.Column("visit_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "customer_id",
            sa.String(length=64),
            sa.ForeignKey("customers.customer_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("appointment_date", sa.Date(), nullable=False),
        sa.Column("preferred_slot", sa.String(length=32), nullable=False),
        sa.Column("appliance_type", sa.String(length=64), nullable=False),
        sa.Column("repair_problem", sa.Text(), nullable=True),
        sa.Column("address_landmark", sa.String(length=300), nullable=True),
        sa.Column("booking_status", sa.String(length=32), nullable=False),
        sa.Column("confirmation_status", sa.String(length=32), nullable=False),
        sa.Column(
            "assigned_technician_id",
            sa.String(length=64),
            sa.ForeignKey("technicians.technician_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "waiting_list",
        sa.Column("waiting_list_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "customer_id",
            sa.String(length=64),
            sa.ForeignKey("customers.customer_id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("queue_position", sa.Integer(), nullable=False, unique=True),
        sa.Column("waiting_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "call_responses",
        sa.Column("call_response_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "customer_id",
            sa.String(length=64),
            sa.ForeignKey("customers.customer_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "visit_id",
            sa.String(length=64),
            sa.ForeignKey("visits.visit_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("call_id", sa.String(length=64), nullable=False, unique=True),
        sa.Column("selected_language", sa.String(length=32), nullable=True),
        sa.Column("customer_response", sa.String(length=64), nullable=True),
        sa.Column("call_status", sa.String(length=64), nullable=False),
        sa.Column("response_timestamp", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "final_schedule",
        sa.Column("schedule_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "visit_id",
            sa.String(length=64),
            sa.ForeignKey("visits.visit_id", ondelete="SET NULL"),
            nullable=True,
            unique=True,
        ),
        sa.Column(
            "customer_id",
            sa.String(length=64),
            sa.ForeignKey("customers.customer_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column(
            "technician_id",
            sa.String(length=64),
            sa.ForeignKey("technicians.technician_id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("appointment_date", sa.Date(), nullable=False),
        sa.Column("start_time", sa.String(length=5), nullable=False),
        sa.Column("end_time", sa.String(length=5), nullable=False),
        sa.Column("allocation_status", sa.String(length=32), nullable=False),
        sa.Column("decision_reason", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "technician_id",
            "appointment_date",
            "start_time",
            "end_time",
            name="uq_final_schedule_tech_date_slot",
        ),
    )

    # PostgreSQL-level exclusion constraint preventing overlapping time ranges per technician/date
    op.execute(
        """
        ALTER TABLE final_schedule
        ADD CONSTRAINT excl_final_schedule_no_overlap
        EXCLUDE USING gist (
            technician_id WITH =,
            appointment_date WITH =,
            int4range(
                split_part(start_time, ':', 1)::int * 60 + split_part(start_time, ':', 2)::int,
                split_part(end_time, ':', 1)::int * 60 + split_part(end_time, ':', 2)::int,
                '[)'
            ) WITH &&
        );
        """
    )


def downgrade() -> None:
    op.drop_table("final_schedule")
    op.drop_table("call_responses")
    op.drop_table("waiting_list")
    op.drop_table("visits")
    op.drop_table("technicians")
    op.drop_table("customers")
