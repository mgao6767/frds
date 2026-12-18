-- Made-up tables for frds.io's Databases screenshots (scripts/site-shots.py databases): 300 sample firms over
-- 2008-2023, every number random. Nothing here is taken from, named after or shaped like any data vendor's
-- product: the schemas, tables, columns and firms are plain words of this file's own. Run as the database's owner
-- on a PostgreSQL server of your own; the role 'reader' is the one the app signs in as.
DROP SCHEMA IF EXISTS firms CASCADE; DROP SCHEMA IF EXISTS markets CASCADE;
CREATE SCHEMA firms; CREATE SCHEMA markets;
SELECT setseed(0.42);
CREATE TABLE firms.companies AS
SELECT 'F' || lpad(i::text, 4, '0') AS firm_id,
       'Sample firm ' || lpad(i::text, 3, '0') AS name,
       (ARRAY['Food','Chemicals','Machinery','Vehicles','Transport','Utilities','Retail','Restaurants','Software','Health care','Energy','Paper'])[1 + (i * 5) % 12] AS industry
FROM generate_series(1, 300) i;
CREATE TABLE firms.annual_financials AS
SELECT c.firm_id, y AS fiscal_year, make_date(y, 12, 31) AS year_end,
       round((a)::numeric, 3) AS total_assets, round((a * l)::numeric, 3) AS total_liabilities,
       round((a * (0.6 + random()))::numeric, 3) AS sales,
       round((a * (random() * 0.16 - 0.04))::numeric, 3) AS net_income,
       round((a * (1 - l))::numeric, 3) AS equity, c.industry
FROM firms.companies c CROSS JOIN generate_series(2008, 2023) y
CROSS JOIN LATERAL (SELECT exp(4 + random() * 6) * (1 + (y - 2008) * 0.03) AS a, 0.25 + random() * 0.5 + (y - 2008) * 0.004 AS l
                    WHERE c.firm_id IS NOT NULL) v;  -- per firm, not once a year
COMMENT ON TABLE firms.companies IS 'Sample firms (made up)';
COMMENT ON TABLE firms.annual_financials IS 'Annual financials (made up)';
COMMENT ON COLUMN firms.annual_financials.firm_id IS 'Firm identifier';
COMMENT ON COLUMN firms.annual_financials.fiscal_year IS 'Fiscal year';
COMMENT ON COLUMN firms.annual_financials.year_end IS 'Fiscal year end';
COMMENT ON COLUMN firms.annual_financials.total_assets IS 'Total assets';
COMMENT ON COLUMN firms.annual_financials.total_liabilities IS 'Total liabilities';
COMMENT ON COLUMN firms.annual_financials.sales IS 'Sales';
COMMENT ON COLUMN firms.annual_financials.net_income IS 'Net income';
COMMENT ON COLUMN firms.annual_financials.equity IS 'Equity';
COMMENT ON COLUMN firms.annual_financials.industry IS 'Industry';
CREATE TABLE markets.monthly_returns AS
SELECT 'F' || lpad(i::text, 4, '0') AS firm_id, (make_date(2023, 1, 1) + (m || ' month')::interval - interval '1 day')::date AS month_end,
       round((random() * 0.2 - 0.09)::numeric, 6) AS return, round((5 + random() * 120)::numeric, 2) AS price
FROM generate_series(1, 300) i CROSS JOIN generate_series(1, 12) m;
COMMENT ON TABLE markets.monthly_returns IS 'Monthly returns (made up)';
GRANT USAGE ON SCHEMA firms, markets TO reader;
GRANT SELECT ON ALL TABLES IN SCHEMA firms, markets TO reader;
SELECT count(*) FROM firms.annual_financials;
