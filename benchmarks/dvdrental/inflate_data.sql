-- Default multiplier is 10: enough repeated rental/payment history to make local index and
-- cache changes measurable while remaining inexpensive. Run with: psql -v multiplier=10 -f inflate_data.sql
-- The script copies only the original rows, shifts each copy one year, maps copied payments to
-- their copied rentals, and therefore preserves all rental/payment foreign-key relationships.
\if :{?multiplier}
\else
\set multiplier 10
\endif

BEGIN;
CREATE TEMP TABLE phase0_source_rental AS TABLE rental;
CREATE TEMP TABLE phase0_source_payment AS TABLE payment;

INSERT INTO rental (rental_date, inventory_id, customer_id, return_date, staff_id, last_update)
SELECT r.rental_date + make_interval(days => s.copy_number * 365), r.inventory_id, r.customer_id,
       r.return_date + make_interval(days => s.copy_number * 365), r.staff_id, CURRENT_TIMESTAMP
FROM phase0_source_rental r
CROSS JOIN generate_series(1, :multiplier::integer - 1) AS s(copy_number);

CREATE TEMP TABLE phase0_rental_map AS
SELECT src.rental_id AS source_rental_id, s.copy_number, copied.rental_id AS copied_rental_id
FROM phase0_source_rental src
CROSS JOIN generate_series(1, :multiplier::integer - 1) AS s(copy_number)
JOIN rental copied ON copied.inventory_id = src.inventory_id
                AND copied.customer_id = src.customer_id
                AND copied.rental_date = src.rental_date + make_interval(days => s.copy_number * 365);

INSERT INTO payment (customer_id, staff_id, rental_id, amount, payment_date)
SELECT p.customer_id, p.staff_id, m.copied_rental_id, p.amount,
       p.payment_date + make_interval(days => m.copy_number * 365)
FROM phase0_source_payment p
JOIN phase0_rental_map m ON m.source_rental_id = p.rental_id;

ANALYZE rental;
ANALYZE payment;
COMMIT;
