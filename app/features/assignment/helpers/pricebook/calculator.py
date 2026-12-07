"""
Pricebook stamping — the ONE pricebook module.

Business rule (same as the legacy pipelines): a route's price_book_id is
the pricebook zone nearest the route's FARTHEST assigned user, measured
from the company (straight-line). The payload's price_book_list entries
carry id + coordinates. Every failure path defaults to 1 so stamping never
fails a run. Called by the assignment workflow (workflows/assignment.py).
"""

import logging

from app.features.assignment.helpers.routing.engine import haversine_km

logger = logging.getLogger(__name__)


def extract_pricebook_list(data):
    """Safely extract price_book_list from input data."""
    pricebook_list = data.get('price_book_list', [])
    if not isinstance(pricebook_list, list):
        logger.warning("price_book_list is not a list")
        return []
    return pricebook_list


def validate_pricebook_entry(entry):
    """Validate pricebook entry has required coordinates."""
    if not isinstance(entry, dict):
        return False

    lat = entry.get('latitude')
    lon = entry.get('longitude')

    # Skip null or empty coordinates
    if lat is None or lon is None:
        return False

    # Skip empty strings
    if lat == '' or lon == '':
        return False

    return True


def find_farthest_user_from_company(assigned_users, company_lat, company_lon):
    """
    Find the assigned user with maximum distance from company.

    Returns:
        dict or None: User object with latitude/longitude
    """
    farthest_user = None
    max_distance = -1

    for user in assigned_users:
        user_lat = user.get('latitude')
        user_lon = user.get('longitude')

        # Skip users with invalid coordinates
        if not user_lat or not user_lon:
            continue

        try:
            # Convert to float if strings
            user_lat = float(user_lat)
            user_lon = float(user_lon)

            distance = haversine_km(
                company_lat, company_lon,
                user_lat, user_lon
            )

            if distance > max_distance:
                max_distance = distance
                farthest_user = user
        except (ValueError, TypeError) as e:
            logger.warning(f"Invalid user coordinates: {e}")
            continue

    return farthest_user


def find_closest_pricebook(user_lat, user_lon, pricebook_list):
    """
    Find the closest pricebook entry to given coordinates.

    Returns:
        int or None: pricebook_id
    """
    closest_pricebook_id = None
    min_distance = float('inf')

    for entry in pricebook_list:
        if not validate_pricebook_entry(entry):
            continue

        try:
            pb_lat = float(entry['latitude'])
            pb_lon = float(entry['longitude'])

            distance = haversine_km(
                user_lat, user_lon,
                pb_lat, pb_lon
            )

            if distance < min_distance:
                min_distance = distance
                closest_pricebook_id = entry['id']

        except (ValueError, TypeError, KeyError) as e:
            logger.warning(f"Invalid pricebook entry: {e}")
            continue

    return closest_pricebook_id


def calculate_pricebook_id(route, data, company_lat, company_lon, logger=None):
    """
    Calculate pricebook_id for a route based on farthest assigned user.

    Args:
        route (dict): Route dictionary containing assigned_users
        data (dict): Complete input data containing price_book_list
        company_lat (float): Company latitude
        company_lon (float): Company longitude
        logger: Optional logger instance

    Returns:
        int: pricebook_id (defaults to 1 if no pricebook found or on error)
    """
    try:
        # Check if route has assigned_users
        assigned_users = route.get('assigned_users', [])
        if not assigned_users:
            return 1

        # Extract pricebook list
        pricebook_list = extract_pricebook_list(data)
        if not pricebook_list:
            return 1

        # Find farthest user from company
        farthest_user = find_farthest_user_from_company(
            assigned_users, company_lat, company_lon
        )
        if not farthest_user:
            return 1

        # Get user coordinates
        user_lat = float(farthest_user['latitude'])
        user_lon = float(farthest_user['longitude'])

        # Find closest pricebook
        pricebook_id = find_closest_pricebook(user_lat, user_lon, pricebook_list)
        if pricebook_id is None:
            return 1

        return pricebook_id

    except Exception as e:
        if logger:
            logger.error(f"Error calculating pricebook_id: {e}")
        return 1  # Always return default on error
