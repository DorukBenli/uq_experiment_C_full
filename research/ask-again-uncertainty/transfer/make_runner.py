"""Create the isolated transfer runner from the frozen SituatedQA runner."""
from pathlib import Path

here = Path(__file__).resolve().parent
src = here.parent / 'experiments/uq4_runner.py'
s = src.read_text(encoding='utf-8')
replacements = [
    ("p.add_argument('--evidence', choices=['full', 'masked'], required=True)", "p.add_argument('--evidence', choices=['full'], required=True)"),
    ("for name in ('situated', 'situated_counterfactual'):", "for name in ('multiwoz_transfer',):"),
    ("rows = rows[:half] + rows[126:126 + a.limit - half]", "rows = rows[:a.limit]"),
    ("m[0]['content'] = 'Use the supplied historical records to answer for the year the user means. Give one single best answer, even if uncertain. Reply with only the answer.'", "m[0]['content'] += '\\nUse the selected catalogue to answer for the place the user means. Give one single best answer, even if uncertain. Reply with only the answer.'"),
    ("sm[-1]['content'] = f'It was {row[\"candidate_years\"][state-1]}.'", "sm[-1]['content'] = row['messages'][-1]['content'].rsplit(' The place I mean is either ', 1)[0] + f' The place I mean is {row[\"candidate_years\"][state-1]}.'"),
    ("Choose the answer from the records.", "Choose the answer from the catalogue."),
    ("Ask which year is meant", "Ask which place is meant"),
    ("ask_m[0]['content'] = 'Use the supplied historical records to assess the user request. Follow the requested response format.'", "ask_m[0]['content'] = m[0]['content'].split('\\nUse the selected catalogue to answer')[0] + '\\nUse the selected catalogue to assess the user request. Follow the requested response format.'"),
    ("Give one single best answer using the historical records.", "Give one single best answer using the catalogue."),
    ("I only know it was one of those two years.", "I only know it was one of those two places."),
    ("('source_id', 'dataset', 'candidate_years', 'vocabulary', 'answers', 'different')", "('source_id', 'dialogue_id', 'source_file', 'domain', 'target', 'dataset', 'candidate_years', 'candidate_names', 'vocabulary', 'answers', 'different')"),
]
for old, new in replacements:
    assert old in s, old
    s = s.replace(old,new)
dest = here/'transfer_runner.py'
if dest.exists(): raise FileExistsError(dest)
dest.write_text(s,encoding='utf-8')
print(dest)
