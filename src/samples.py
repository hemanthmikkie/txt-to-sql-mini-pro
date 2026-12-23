"""Built-in business database schemas, sample SQLite data, and example prompts."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class SampleDataset:
    """A self-contained business database sample with DDL, seed SQL, and example requests."""

    name: str
    description: str
    ddl: str
    seed_sql: str
    valid_questions: list[str]
    trap_questions: list[str]


ECOMMERCE_SAMPLE = SampleDataset(
    name="E-Commerce Orders & Products",
    description="Customers, products, orders, and order line items for retail reporting.",
    ddl="""CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    country TEXT NOT NULL,
    signup_date DATE NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price DECIMAL(10, 2) NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date DATE NOT NULL,
    status TEXT NOT NULL, -- e.g. 'completed', 'pending', 'cancelled'
    total_amount DECIMAL(10, 2) NOT NULL
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    line_total DECIMAL(10, 2) NOT NULL
);""",
    seed_sql="""
INSERT INTO customers VALUES
(1, 'Aarav Sharma', 'aarav@example.com', 'India', '2025-02-14'),
(2, 'Maya Lin', 'maya@example.com', 'USA', '2025-05-03'),
(3, 'Liam Carter', 'liam@example.com', 'UK', '2025-08-19'),
(4, 'Sofia Rossi', 'sofia@example.com', 'Germany', '2026-01-10');

INSERT INTO products VALUES
(101, 'Wireless Mouse', 'Electronics', 29.99),
(102, 'Mechanical Keyboard', 'Electronics', 89.50),
(103, 'Standing Desk Mat', 'Office', 45.00),
(104, 'Ceramic Mug', 'Home', 18.00);

INSERT INTO orders VALUES
(1001, 1, '2026-01-15', 'completed', 119.49),
(1002, 2, '2026-01-20', 'completed', 90.00),
(1003, 1, '2026-02-04', 'cancelled', 18.00),
(1004, 3, '2026-02-12', 'completed', 179.00),
(1005, 4, '2026-03-01', 'pending', 29.99);

INSERT INTO order_items VALUES
(1, 1001, 101, 1, 29.99),
(2, 1001, 102, 1, 89.50),
(3, 1002, 103, 2, 90.00),
(4, 1003, 104, 1, 18.00),
(5, 1004, 102, 2, 179.00),
(6, 1005, 101, 1, 29.99);
""",
    valid_questions=[
        "Show total revenue and number of orders for each product category.",
        "List the top 3 customers by total spending on completed orders.",
        "How many orders were placed in each status?",
        "Which products have never been ordered?",
    ],
    trap_questions=[
        "Calculate the profit margin for each product category (cost is not in schema).",
        "List all orders with customer phone number and shipping carrier.",
        "Show average delivery time in days by country.",
    ],
)

SAAS_SAMPLE = SampleDataset(
    name="SaaS Subscriptions & Billing",
    description="B2B accounts, subscription plans, active subscriptions, and monthly invoices.",
    ddl="""CREATE TABLE accounts (
    account_id INTEGER PRIMARY KEY,
    company_name TEXT NOT NULL,
    industry TEXT NOT NULL,
    created_at DATE NOT NULL
);

CREATE TABLE plans (
    plan_id INTEGER PRIMARY KEY,
    plan_name TEXT NOT NULL,
    monthly_price DECIMAL(10, 2) NOT NULL
);

CREATE TABLE subscriptions (
    subscription_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    plan_id INTEGER NOT NULL REFERENCES plans(plan_id),
    start_date DATE NOT NULL,
    status TEXT NOT NULL -- 'active', 'churned', 'trial'
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    subscription_id INTEGER NOT NULL REFERENCES subscriptions(subscription_id),
    billing_month TEXT NOT NULL,
    amount_due DECIMAL(10, 2) NOT NULL,
    paid BOOLEAN NOT NULL
);""",
    seed_sql="""
INSERT INTO accounts VALUES
(1, 'Acme Analytics', 'FinTech', '2025-01-12'),
(2, 'Northstar Retail', 'Retail', '2025-04-08'),
(3, 'Beacon Health', 'Healthcare', '2025-09-22');

INSERT INTO plans VALUES
(10, 'Starter', 49.00),
(20, 'Growth', 199.00),
(30, 'Enterprise', 599.00);

INSERT INTO subscriptions VALUES
(100, 1, 30, '2025-02-01', 'active'),
(101, 2, 20, '2025-05-01', 'active'),
(102, 3, 10, '2025-10-01', 'churned');

INSERT INTO invoices VALUES
(501, 100, '2026-01', 599.00, 1),
(502, 100, '2026-02', 599.00, 1),
(503, 101, '2026-02', 199.00, 0),
(504, 102, '2026-01', 49.00, 1);
""",
    valid_questions=[
        "What is the total unpaid invoice amount by company name?",
        "Count how many active subscriptions exist for each plan.",
        "Show total billed revenue per industry.",
    ],
    trap_questions=[
        "Show churn reason and account manager name for churned accounts.",
        "List monthly active users (MAU) per company.",
    ],
)

HR_SAMPLE = SampleDataset(
    name="HR & Payroll",
    description="Departments, employees, and annual salary records.",
    ddl="""CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    department_name TEXT NOT NULL,
    location TEXT NOT NULL
);

CREATE TABLE employees (
    employee_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(department_id),
    role_title TEXT NOT NULL,
    hire_date DATE NOT NULL
);

CREATE TABLE salaries (
    salary_id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES employees(employee_id),
    annual_salary DECIMAL(12, 2) NOT NULL,
    effective_date DATE NOT NULL
);""",
    seed_sql="""
INSERT INTO departments VALUES
(1, 'Engineering', 'Bengaluru'),
(2, 'Sales', 'Mumbai'),
(3, 'Operations', 'Delhi');

INSERT INTO employees VALUES
(10, 'Priya Nair', 1, 'Senior Engineer', '2023-03-15'),
(11, 'Rohan Mehta', 1, 'Data Engineer', '2024-07-01'),
(12, 'Ananya Verma', 2, 'Account Executive', '2024-01-10'),
(13, 'Kabir Das', 3, 'Operations Lead', '2022-11-20');

INSERT INTO salaries VALUES
(1, 10, 145000.00, '2025-04-01'),
(2, 11, 110000.00, '2025-04-01'),
(3, 12, 95000.00, '2025-04-01'),
(4, 13, 120000.00, '2025-04-01');
""",
    valid_questions=[
        "What is the average annual salary per department?",
        "List all employees hired after January 1, 2024 along with their department name.",
        "Which department has the highest total payroll?",
    ],
    trap_questions=[
        "Show each employee's performance rating and bonus payout.",
        "List employees who work remotely more than 3 days a week.",
    ],
)

USERS_SAMPLE = SampleDataset(
    name="Users Directory (Quick Example)",
    description="Minimal users table matching Table users(id, name, age, city) for quick verification.",
    ddl="""CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER NOT NULL,
    city TEXT NOT NULL
);""",
    seed_sql="""
INSERT INTO users VALUES
(1, 'Asha', 28, 'Bengaluru'),
(2, 'Rahul', 22, 'Pune'),
(3, 'Neha', 31, 'Hyderabad'),
(4, 'Vikram', 25, 'Chennai');
""",
    valid_questions=[
        "Show all users older than 25",
        "Count users in each city",
    ],
    trap_questions=[
        "Show all users who placed orders over $100",
        "show recent users",
    ],
)

HEALTHCARE_SAMPLE = SampleDataset(
    name="Healthcare Patients & Visits",
    description="Hospital patients, doctors, and clinic visits for medical operations reporting.",
    ddl="""CREATE TABLE patients (
    patient_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    age INTEGER NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE doctors (
    doctor_id INTEGER PRIMARY KEY,
    doctor_name TEXT NOT NULL,
    specialty TEXT NOT NULL
);

CREATE TABLE visits (
    visit_id INTEGER PRIMARY KEY,
    patient_id INTEGER NOT NULL REFERENCES patients(patient_id),
    doctor_id INTEGER NOT NULL REFERENCES doctors(doctor_id),
    visit_date DATE NOT NULL,
    fee DECIMAL(10, 2) NOT NULL
);""",
    seed_sql="""
INSERT INTO patients VALUES
(1, 'Anjali Rao', 34, 'Bengaluru'),
(2, 'Suresh Kumar', 62, 'Chennai'),
(3, 'Meera Iyer', 29, 'Mumbai');

INSERT INTO doctors VALUES
(10, 'Dr. Kavita Sen', 'Cardiology'),
(11, 'Dr. Arjun Verma', 'Orthopedics');

INSERT INTO visits VALUES
(100, 1, 10, '2026-01-12', 1200.00),
(101, 2, 10, '2026-02-05', 1500.00),
(102, 3, 11, '2026-02-18', 900.00);
""",
    valid_questions=[
        "Show all patients older than 30",
        "Show total fee of visits per specialty",
        "Count visits per city",
    ],
    trap_questions=[
        "Show patients prescribed blood pressure medication",
        "show recent visits",
    ],
)

EDUCATION_SAMPLE = SampleDataset(
    name="University Students & Enrollments",
    description="Students, courses, and exam scores for academic analytics.",
    ddl="""CREATE TABLE students (
    student_id INTEGER PRIMARY KEY,
    student_name TEXT NOT NULL,
    major TEXT NOT NULL,
    enrollment_year INTEGER NOT NULL
);

CREATE TABLE courses (
    course_id INTEGER PRIMARY KEY,
    course_title TEXT NOT NULL,
    credits INTEGER NOT NULL
);

CREATE TABLE enrollments (
    enrollment_id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(student_id),
    course_id INTEGER NOT NULL REFERENCES courses(course_id),
    score DECIMAL(5, 2) NOT NULL
);""",
    seed_sql="""
INSERT INTO students VALUES
(1, 'Diya Patel', 'Computer Science', 2024),
(2, 'Karan Malhotra', 'Mathematics', 2023),
(3, 'Nisha Reddy', 'Computer Science', 2025);

INSERT INTO courses VALUES
(101, 'Databases', 4),
(102, 'Linear Algebra', 3);

INSERT INTO enrollments VALUES
(1, 1, 101, 91.5),
(2, 2, 102, 84.0),
(3, 3, 101, 76.0);
""",
    valid_questions=[
        "Show average score per course_title",
        "Count students per major",
        "Show enrollments with score above 80",
    ],
    trap_questions=[
        "List students with attendance below 75%",
        "Show top students",
    ],
)

SAMPLE_DATASETS: dict[str, SampleDataset] = {
    USERS_SAMPLE.name: USERS_SAMPLE,
    ECOMMERCE_SAMPLE.name: ECOMMERCE_SAMPLE,
    SAAS_SAMPLE.name: SAAS_SAMPLE,
    HR_SAMPLE.name: HR_SAMPLE,
    HEALTHCARE_SAMPLE.name: HEALTHCARE_SAMPLE,
    EDUCATION_SAMPLE.name: EDUCATION_SAMPLE,
}


def build_sample_sqlite_connection(sample: SampleDataset) -> sqlite3.Connection:
    """Create an in-memory SQLite database populated with the sample schema and seed data."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(sample.ddl)
    conn.executescript(sample.seed_sql)
    return conn
