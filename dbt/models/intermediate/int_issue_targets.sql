-- Each issue's target labels (via the seed) and whether its labels can be trusted.
with labels as (
    select * from {{ ref('stg_issue_labels') }}
),

mapping as (
    select * from {{ ref('label_mapping') }}
),

targets as (
    select
        l.repo,
        l.issue_number,
        case
            when m.target_label is not null then m.target_label
            when l.label like 'kind/%' then 'kind/other'
            when l.label like 'sig/%' then 'sig/other'
        end as target_label
    from labels as l
    left join mapping as m on m.raw_label = l.label
),

per_issue as (
    select
        repo,
        issue_number,
        array_agg(distinct target_label order by target_label) as target_labels
    from targets
    where target_label is not null
    group by repo, issue_number
)

select
    i.repo,
    i.issue_number,
    i.created_at,
    i.title,
    i.body,
    coalesce(p.target_labels, array[]::text[]) as target_labels,
    (i.state = 'closed' or i.labels ? 'triage/accepted') as labels_settled
from {{ ref('stg_issues') }} as i
left join per_issue as p
    on p.repo = i.repo and p.issue_number = i.issue_number
