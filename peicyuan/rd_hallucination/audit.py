"""Blind Type-B audit workbook with definitions and separate hidden reveal sheet."""
import argparse
import json
import re
from pathlib import Path
from .common import MAPPER_DESCRIPTION, identity, index_records, input_records, record_path
from .official import ARTIFACTS, MAPPING_PROMPT
from .reliability import stratified
from .validate import ACCEPTABLE, classify, validate


def generate(predictions, mappings, output, n=50, seed=42, handled=()):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    if Path(output).exists():
        raise FileExistsError(output)
    chosen = stratified(predictions, n, seed, by_label=True)
    labels = {r['sample']['label'] for r in chosen}
    if labels != {'fake', 'real'}:
        raise ValueError('Audit requires both fake and real responses')
    mapping = index_records(mappings)
    validation = {(r['batch'], r['task'], r['runner_sample_id']): r for r in validate(mappings, handled)}
    wb = Workbook()
    audit = wb.active
    audit.title = 'Blind audit'
    audit.append(['audit_id', 'response_text'] + ['Human: ' + k for k in ARTIFACTS] + ['notes'])
    reveal = wb.create_sheet('Mapper reveal')
    reveal.append(['audit_id', 'batch', 'task', 'runner_sample_id', 'label'] + list(ARTIFACTS) + ['validation_status'])
    definitions = wb.create_sheet('Definitions')
    definitions.append(['Artifact', 'Official definition'])
    definitions.append(['Source', 'TriDF/3_Benchmark/mapping_prompt.py @ f041a19c4b292f83233a72b48e3241b4867c7ad7'])
    definitions.append(['Instructions', MAPPER_DESCRIPTION + '\nRead each response and mark every Human column True/False. Leave uncertain cells blank and explain in notes. Unhide Mapper reveal only after blind judgments. Hidden sheets are not access control.'])
    matches = re.findall(r'^\*\s*\*\*(.*?)\*\*\s*\n\s*\* \*\*Definition\*\*: (.+)', MAPPING_PROMPT, re.M)
    if [k for k, _ in matches] != list(ARTIFACTS):
        raise ValueError('Could not extract all official artifact definitions')
    for key, definition in matches:
        definitions.append([key, definition])
    for number, row in enumerate(chosen, 1):
        key = identity(row)
        if key not in mapping:
            raise ValueError(f'Missing mapping for audit: {key}')
        if record_path(row) != record_path(mapping[key]):
            raise ValueError(f'Audit path/identity mismatch: {key}')
        status, parsed, _ = classify(mapping[key].get('response'))
        if status not in ACCEPTABLE and not validation[key]['handled']:
            raise ValueError(f'Invalid audit mapping: {key}')
        if len(row.get('response', '')) > 32767:
            raise ValueError(f'Response exceeds Excel cell text limit: {key}')
        audit.append([f'A{number:03}', row.get('response', '')] + [None] * (len(ARTIFACTS) + 1))
        reveal.append([f'A{number:03}', *key, row['sample']['label']] +
                      [parsed.get(k, False) for k in ARTIFACTS] + [status])
    reveal.sheet_state = 'hidden'
    for sheet in wb:
        sheet.oddHeader.center.text = MAPPER_DESCRIPTION
        sheet.row_dimensions[1].height = 75
        sheet.freeze_panes = 'C2' if sheet == audit else 'A2'
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color='FFFFFF')
            cell.fill = PatternFill('solid', fgColor='24445C')
        for row in sheet:
            for cell in row:
                # Model text must stay text, even if it starts with '='.
                if isinstance(cell.value, str):
                    cell.data_type = 's'
                cell.alignment = Alignment(vertical='top', wrap_text=True)
        for col in sheet.columns:
            sheet.column_dimensions[col[0].column_letter].width = 24
    audit.column_dimensions['A'].width = 12
    audit.column_dimensions['B'].width = 100
    for i in range(2, n + 2):
        text = audit.cell(i, 2).value or ''
        estimated_lines = sum(max(1, (len(line) + 94) // 95) for line in text.split('\n'))
        audit.row_dimensions[i].height = min(409, max(90, estimated_lines * 16))
    definitions.column_dimensions['B'].width = 120
    for i in range(2, definitions.max_row + 1):
        definitions.row_dimensions[i].height = 60
    dv = DataValidation(type='list', formula1='"True,False"', allow_blank=True)
    audit.add_data_validation(dv)
    from openpyxl.utils import get_column_letter
    dv.add(f'C2:{get_column_letter(2+len(ARTIFACTS))}{n+1}')
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    return [identity(r) for r in chosen]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', required=True, action='append', help='Repeat BATCH=PATH for each run')
    p.add_argument('--mapping', required=True, action='append', help='Repeat BATCH=PATH for each run')
    p.add_argument('--output', required=True)
    p.add_argument('--n', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--handled-list', help='One JSON array; merge batch-specific handled lists first')
    a = p.parse_args()
    handled = json.loads(Path(a.handled_list).read_text(encoding='utf-8')) if a.handled_list else []
    generate(input_records(a.predictions), input_records(a.mapping), a.output, a.n, a.seed, handled)


if __name__ == '__main__':
    main()
