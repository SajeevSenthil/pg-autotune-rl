\set days_back :days_back
\set result_limit :result_limit
SELECT f.film_id, f.title, COUNT(*) AS rentals
FROM rental r
JOIN inventory i ON i.inventory_id = r.inventory_id
JOIN film f ON f.film_id = i.film_id
WHERE r.rental_date >= (SELECT max(rental_date) FROM rental) - (:days_back * INTERVAL '1 day')
GROUP BY f.film_id, f.title
ORDER BY rentals DESC, f.title
LIMIT :result_limit;
