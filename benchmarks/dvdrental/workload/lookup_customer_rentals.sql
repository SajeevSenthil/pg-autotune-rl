\set customer_id :customer_id
SELECT r.rental_id, r.rental_date, r.return_date, f.title, f.rental_rate
FROM rental r
JOIN inventory i ON i.inventory_id = r.inventory_id
JOIN film f ON f.film_id = i.film_id
WHERE r.customer_id = :customer_id
ORDER BY r.rental_date DESC
LIMIT 20;
