\set overdue_days :overdue_days
\set result_limit :result_limit
SELECT r.rental_id, r.customer_id, r.rental_date, p.amount
FROM rental r
JOIN inventory i ON i.inventory_id = r.inventory_id
JOIN film f ON f.film_id = i.film_id
LEFT JOIN payment p ON p.rental_id = r.rental_id
WHERE (r.return_date IS NULL OR r.return_date > r.rental_date + (f.rental_duration * INTERVAL '1 day'))
  AND r.rental_date < (SELECT max(rental_date) FROM rental) - (:overdue_days * INTERVAL '1 day')
ORDER BY r.rental_date
LIMIT :result_limit;
