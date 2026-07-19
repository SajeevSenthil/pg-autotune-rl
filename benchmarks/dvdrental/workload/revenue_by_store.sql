\set store_id :store_id
\set days_back :days_back
SELECT i.store_id, COUNT(*) AS payments, SUM(p.amount) AS revenue
FROM payment p
JOIN rental r ON r.rental_id = p.rental_id
JOIN inventory i ON i.inventory_id = r.inventory_id
WHERE i.store_id = :store_id
  -- DVD Rental is historical data: anchor the window to its newest real payment,
  -- rather than the machine's current clock.
  AND p.payment_date >= (SELECT max(payment_date) FROM payment) - (:days_back * INTERVAL '1 day')
GROUP BY i.store_id;
