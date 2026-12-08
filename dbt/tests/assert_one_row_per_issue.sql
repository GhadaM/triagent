-- Fails if staging kept more than one snapshot of an issue.
select repo, issue_number, count(*) as snapshots
from {{ ref('stg_issues') }}
group by repo, issue_number
having count(*) > 1
