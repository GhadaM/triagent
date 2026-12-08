-- Fails if a broken ingestion left too little data to train on.
select count(*) as train_rows
from {{ ref('fct_training_issues') }}
where split = 'train'
having count(*) < {{ var('min_train_rows') }}
