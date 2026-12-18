-- Made-up tables for frds.io's Databases screenshots (scripts/site-shots.py databases), in the shape of
-- a research data service's: 300 invented firms over 2008-2023, every number random. Run as the
-- database's owner on a PostgreSQL server of your own; the role 'reader' is the one the app signs in as.
DROP SCHEMA IF EXISTS comp CASCADE; DROP SCHEMA IF EXISTS crsp CASCADE;
CREATE SCHEMA comp; CREATE SCHEMA crsp;
SELECT setseed(0.42);
CREATE TABLE comp.company AS
SELECT lpad((1000 + i * 7)::text, 6, '0') AS gvkey,
       (ARRAY['Ardent','Bluehill','Cobalt','Driftwood','Ember','Fernway','Granite','Harbor','Ironleaf','Juniper','Kestrel','Lumen','Marlow','Northgate','Oakridge','Pinecrest','Quarry','Redfern','Silverline','Tidewater'])[1 + i % 20]
       || ' ' || (ARRAY['Tools','Foods','Systems','Energy','Health','Retail','Logistics','Materials','Media','Labs','Holdings','Motors'])[1 + (i * 7) % 12] || ' Inc' AS conm,
       (ARRAY[2000,2834,3571,3711,4512,4911,5411,5812,7372,8062,1311,2621])[1 + (i * 5) % 12] AS sic
FROM generate_series(1, 300) i;
CREATE TABLE comp.funda AS
SELECT c.gvkey, make_date(y, 12, 31) AS datadate, y AS fyear, c.conm,
       'INDL'::text AS indfmt, 'STD'::text AS datafmt, 'D'::text AS popsrc, 'C'::text AS consol,
       round((a)::numeric, 3) AS at, round((a * l)::numeric, 3) AS lt,
       round((a * (0.6 + random()))::numeric, 3) AS sale,
       round((a * (random() * 0.16 - 0.04))::numeric, 3) AS ni,
       round((a * (1 - l))::numeric, 3) AS ceq, c.sic AS sich
FROM comp.company c CROSS JOIN generate_series(2008, 2023) y
CROSS JOIN LATERAL (SELECT exp(4 + random() * 6) * (1 + (y - 2008) * 0.03) AS a, 0.25 + random() * 0.5 + (y - 2008) * 0.004 AS l
                    WHERE c.gvkey IS NOT NULL) v;  -- per firm, not once a year
COMMENT ON TABLE comp.company IS 'Company names and industries';
COMMENT ON TABLE comp.funda IS 'Fundamentals annual';
COMMENT ON COLUMN comp.funda.gvkey IS 'Global company key';
COMMENT ON COLUMN comp.funda.datadate IS 'Data date';
COMMENT ON COLUMN comp.funda.fyear IS 'Fiscal year';
COMMENT ON COLUMN comp.funda.conm IS 'Company name';
COMMENT ON COLUMN comp.funda.at IS 'Assets - total';
COMMENT ON COLUMN comp.funda.lt IS 'Liabilities - total';
COMMENT ON COLUMN comp.funda.sale IS 'Sales/turnover (net)';
COMMENT ON COLUMN comp.funda.ni IS 'Net income (loss)';
COMMENT ON COLUMN comp.funda.ceq IS 'Common/ordinary equity - total';
COMMENT ON COLUMN comp.funda.sich IS 'Standard industrial classification - historical';
CREATE TABLE crsp.msf AS
SELECT 10000 + i AS permno, (make_date(2023, 1, 1) + (m || ' month')::interval - interval '1 day')::date AS date,
       round((random() * 0.2 - 0.09)::numeric, 6) AS ret, round((5 + random() * 120)::numeric, 2) AS prc
FROM generate_series(1, 300) i CROSS JOIN generate_series(1, 12) m;
COMMENT ON TABLE crsp.msf IS 'Monthly stock file';
CREATE VIEW crsp.msenames AS SELECT DISTINCT permno, 'X' || permno AS ticker FROM crsp.msf;
GRANT USAGE ON SCHEMA comp, crsp TO reader;
GRANT SELECT ON ALL TABLES IN SCHEMA comp, crsp TO reader;
SELECT count(*) FROM comp.funda;
