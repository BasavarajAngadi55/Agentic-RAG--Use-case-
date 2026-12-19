"""Milestone 1 (Part B): Pure Open-Source SQLite Business Database (No RAG yet!)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

# Database file will live at: prod_rag_agent/company_ops.db
DB_PATH = Path(__file__).resolve().parent / "company_ops.db"


def get_connection(readonly: bool = False) -> sqlite3.Connection:
    """Opens a SQLite connection and returns rows like Python dicts."""
    if readonly and DB_PATH.exists():
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_sql_db(reset: bool = False) -> None:
    """Creates the 4 core business tables and inserts sample test rows."""
    conn = get_connection()
    cur = conn.cursor()

    if reset:
        for table in ["support_tickets", "orders", "products", "customers"]:
            cur.execute(f"DROP TABLE IF EXISTS {table}")

    # 1. Create the 4 business tables
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            loyalty_tier TEXT NOT NULL CHECK(loyalty_tier IN ('STANDARD', 'VIP'))
        );

        CREATE TABLE IF NOT EXISTS products (
            product_id TEXT PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price REAL NOT NULL,
            stock_qty INTEGER NOT NULL,
            is_final_sale INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            product_id TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            total_amount REAL NOT NULL,
            order_status TEXT NOT NULL,
            days_since_delivery INTEGER NOT NULL,
            FOREIGN KEY(customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY(product_id) REFERENCES products(product_id)
        );

        CREATE TABLE IF NOT EXISTS support_tickets (
            ticket_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            order_id TEXT NOT NULL,
            ticket_type TEXT NOT NULL,
            status TEXT NOT NULL,
            notes TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    # 2. Insert sample data (designed to test real business edge cases!)
    cur.execute("SELECT COUNT(*) FROM customers")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?)",
            [
                ("CUST-101", "Aarav Mehta", "aarav@example.com", "VIP"),
                ("CUST-102", "Sneha Rao", "sneha@example.com", "STANDARD"),
                ("CUST-103", "Rohan Kulkarni", "rohan@example.com", "STANDARD"),
            ],
        )
        cur.executemany(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("SKU-201", "Wireless Pro Headphones", "Electronics", 180.00, 12, 0),
                ("SKU-202", "USB-C Braided Cable", "Accessories", 35.00, 60, 0),
                ("SKU-203", "Clearance Gaming Mousepad", "Accessories", 20.00, 5, 1),
                ("SKU-204", "4K Mechanical Monitor", "Electronics", 320.00, 8, 0),
            ],
        )
        cur.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ORD-9001", "CUST-101", "SKU-201", 1, 180.00, "DELIVERED", 40),
                ("ORD-9002", "CUST-101", "SKU-202", 1, 35.00, "DELIVERED", 10),
                ("ORD-9003", "CUST-102", "SKU-202", 1, 35.00, "DELIVERED", 45),
                ("ORD-9004", "CUST-102", "SKU-203", 1, 20.00, "DELIVERED", 5),
                ("ORD-9005", "CUST-103", "SKU-204", 1, 320.00, "DELIVERED", 120),
            ],
        )

    conn.commit()
    conn.close()


def print_db_snapshot() -> None:
    """Prints customers and orders so we can verify our database works."""
    conn = get_connection(readonly=True)
    print("\n=== CUSTOMERS ===")
    for row in conn.execute("SELECT * FROM customers"):
        print(dict(row))

    print("\n=== ORDERS (Joined with Customer Tier & Product) ===")
    for row in conn.execute(
        """
        SELECT o.order_id, c.full_name, c.loyalty_tier, p.product_name,
               p.category, o.total_amount, o.days_since_delivery
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN products p ON o.product_id = p.product_id
        """
    ):
        print(dict(row))
    conn.close()


if __name__ == "__main__":
    init_sql_db(reset=True)
    print(f"[OK] SQLite database created at: {DB_PATH}")
    print_db_snapshot()