-- Latest snapshot of each issue, with typed columns.
with snapshots as (
    select
        repo,
        number as issue_number,
        updated_at,
        ingested_at,
        payload,
        row_number() over (
            partition by repo, number
            order by updated_at desc, ingested_at desc
        ) as snapshot_rank
    from {{ source('raw', 'issues') }}
)

select
    repo,
    issue_number,
    payload ->> 'title' as title,
    coalesce(payload ->> 'body', '') as body,
    payload ->> 'state' as state,
    payload ->> 'state_reason' as state_reason,
    (payload ->> 'comments')::int as comment_count,
    (payload ->> 'created_at')::timestamptz as created_at,
    updated_at,
    (payload ->> 'closed_at')::timestamptz as closed_at,
    payload -> 'labels' as labels,
    ingested_at
from snapshots
where snapshot_rank = 1
