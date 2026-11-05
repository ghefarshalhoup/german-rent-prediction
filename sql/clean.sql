-- Cleaning step for the ImmoScout24 listings (immo_data.csv).
--
-- Input : view `raw` (the CSV as read by DuckDB, 'NA' parsed as NULL)
-- Output: table `listings`      one row per kept listing, renamed and typed columns
--         table `cleaning_log`  how many rows each rule removed (rules are applied in order)

-- 1. Rename, type and sanity-bound the columns we use.
--    Implausible values in optional fields become NULL instead of dropping the whole row.
CREATE OR REPLACE TABLE staged AS
SELECT
    scoutId                                         AS listing_id,
    date                                            AS scrape_label,
    CASE date
        WHEN 'Sep18' THEN DATE '2018-09-01'
        WHEN 'May19' THEN DATE '2019-05-01'
        WHEN 'Oct19' THEN DATE '2019-10-01'
        WHEN 'Feb20' THEN DATE '2020-02-01'
    END                                             AS scraped_at,
    replace(regio1, '_', '-')                       AS state,
    replace(regio2, '_', ' ')                       AS city,
    replace(regio3, '_', ' ')                       AS district,
    geo_plz                                         AS postcode,
    baseRent                                        AS base_rent,          -- Kaltmiete, EUR/month
    livingSpace                                     AS living_space,       -- m2
    baseRent / nullif(livingSpace, 0)               AS rent_per_sqm,
    noRooms                                         AS rooms,
    CASE WHEN yearConstructed BETWEEN 1800 AND 2021 THEN yearConstructed END   AS year_built,
    CASE WHEN floor BETWEEN -1 AND 40 THEN floor END                           AS floor,
    CASE WHEN numberOfFloors BETWEEN 1 AND 40 THEN numberOfFloors END          AS building_floors,
    CASE WHEN lastRefurbish BETWEEN 1950 AND 2020 THEN lastRefurbish END       AS last_refurbished,
    CASE WHEN thermalChar BETWEEN 5 AND 600 THEN thermalChar END               AS energy_kwh_sqm,
    CASE WHEN noParkSpaces BETWEEN 0 AND 20 THEN noParkSpaces END              AS parking_spaces,
    newlyConst                                      AS newly_built,
    balcony,
    hasKitchen                                      AS fitted_kitchen,
    cellar,
    lift,
    garden,
    condition,
    interiorQual                                    AS interior_quality,
    typeOfFlat                                      AS flat_type,
    heatingType                                     AS heating_type,
    CASE
        WHEN energyEfficiencyClass = 'NO_INFORMATION' THEN NULL
        WHEN energyEfficiencyClass = 'A_PLUS' THEN 'A+'
        ELSE energyEfficiencyClass
    END                                             AS energy_class,
    petsAllowed                                     AS pets_allowed,
    description,
    facilities
FROM raw;

-- 2. Flag rows that cannot be used, first matching rule wins.
CREATE OR REPLACE TABLE flagged AS
SELECT
    *,
    CASE
        WHEN base_rent IS NULL OR living_space IS NULL OR living_space = 0
            THEN '1_missing_rent_or_space'
        WHEN living_space NOT BETWEEN 10 AND 400
            THEN '2_implausible_living_space'
        WHEN base_rent NOT BETWEEN 100 AND 15000
            THEN '3_implausible_rent'
        WHEN rent_per_sqm NOT BETWEEN 2 AND 40
            THEN '4_implausible_rent_per_sqm'
        WHEN rooms IS NULL OR rooms NOT BETWEEN 1 AND 12 OR living_space / rooms < 6
            THEN '5_implausible_rooms'
    END AS drop_reason
FROM staged;

-- 3. Exact re-posts: the same flat (postcode, size, rooms, floor) at the same rent appears in
--    several scrapes. Keep only the most recent posting.
CREATE OR REPLACE TABLE flagged AS
SELECT * REPLACE (
    CASE
        WHEN drop_reason IS NULL
         AND row_number() OVER (
                PARTITION BY postcode, living_space, rooms, coalesce(floor, -99), base_rent,
                             drop_reason IS NULL
                ORDER BY scraped_at DESC, listing_id DESC) > 1
            THEN '6_duplicate_repost'
        ELSE drop_reason
    END AS drop_reason)
FROM flagged;

CREATE OR REPLACE TABLE cleaning_log AS
SELECT coalesce(drop_reason, '7_kept') AS step, count(*) AS n_rows
FROM flagged
GROUP BY 1
ORDER BY 1;

-- 4. Final table. `flat_key` identifies the physical flat even when its rent changed between
--    scrapes; it is used to keep the same flat out of both train and test.
CREATE OR REPLACE TABLE listings AS
SELECT
    * EXCLUDE (drop_reason),
    md5(concat_ws('|', postcode, living_space, rooms, coalesce(floor, -99))) AS flat_key,
    state IN ('Brandenburg', 'Mecklenburg-Vorpommern', 'Sachsen', 'Sachsen-Anhalt', 'Thüringen')
        AS east_germany
FROM flagged
WHERE drop_reason IS NULL
ORDER BY scraped_at, listing_id;

DROP TABLE staged;
DROP TABLE flagged;
