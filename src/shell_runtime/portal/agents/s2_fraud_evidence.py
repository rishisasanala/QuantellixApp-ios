"""Shared recorded-fraud definition for the S2 dashboards and model."""
import hashlib
import pandas as pd

from portal.agents.step1_reporting import _bare, _metric

VERSION = 's2-recorded-fraud-v1'


def recorded_fraud_evidence(df):
    if not isinstance(df, pd.DataFrame):
        return None
    col, _, values, binary = _metric(df, 'S2')
    if not col or _bare(col) not in {'is_fraud', 'fraud_flag'} or not binary:
        return None
    valid = values.notna()
    if not valid.any():
        return None
    flagged = int((values.eq(100) & valid).sum())
    total = int(valid.sum())
    digest = hashlib.sha256((VERSION + str(col)).encode())
    digest.update(pd.util.hash_pandas_object(values, index=True).to_numpy().tobytes())
    return {'source_column': str(col), 'valid_rows': total, 'uploaded_rows': len(df), 'uploaded_columns': len(df.columns),
            'missing_rows': int((~valid).sum()), 'flagged_rows': flagged,
            'unflagged_rows': total - flagged, 'rate': flagged / total * 100,
            'fingerprint': digest.hexdigest()}


def reconcile_s2_dashboard(html, evidence, model_data):
    """Display recorded counts and quarantine model output from a different target."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, 'html.parser')
    recorded = evidence or {}
    model_recorded = (model_data or {}).get('s2_recorded_fraud') or {}
    compatible = bool(recorded and model_recorded.get('fingerprint') == recorded.get('fingerprint')
                      and (model_data or {}).get('target_col') == recorded['source_column']
                      and (model_data or {}).get('task_type') == 'classification')
    hero = soup.select_one('.hero-subtitle')
    if hero:
        if recorded:
            hero.string = (f"{recorded['flagged_rows']:,} of {recorded['valid_rows']:,} records were marked as fraud "
                           f"({recorded['rate']:.2f}%). This is the recorded fraud flag, not a risk score.")
        else:
            hero.string = 'A valid recorded fraud flag is required to calculate the fraud-order count and rate.'
    for tag in soup.select('.hero-tag'):
        if tag.get_text(' ', strip=True).lower().startswith('target:'):
            tag.string = 'Observed metric: recorded fraud flag'
    sections = soup.select('main > .section')
    overview = next((s for s in sections if s.select_one('.section-label') and s.select_one('.section-label').get_text(strip=True) == 'Dataset Overview'), None)
    kpis = next((s for s in sections if s.select_one('.section-label') and s.select_one('.section-label').get_text(strip=True) == 'Key Performance Indicators'), None)
    if overview and recorded:
        for item in overview.select('.overview-item'):
            label, value = item.select_one('.ov-label'), item.select_one('.ov-value')
            if label and value and label.get_text(strip=True).lower() == 'rows':
                value.string = f"{recorded['uploaded_rows']:,}"
            elif label and value and label.get_text(strip=True).lower() == 'columns':
                value.string = f"{recorded['uploaded_columns']:,}"
    if kpis:
        grid = kpis.select_one('.grid')
        if grid:
            grid.clear()
            cards = ([('Records with usable fraud flags', f"{recorded['valid_rows']:,}"),
                      ('Records not marked as fraud', f"{recorded['unflagged_rows']:,}"),
                      ('Records marked as fraud', f"{recorded['flagged_rows']:,}"),
                      ('Recorded fraud-flag rate', f"{recorded['rate']:.2f}%")]
                     if recorded else [('Recorded fraud flag', 'Not available')])
            for label, value in cards:
                card = soup.new_tag('div', attrs={'class': 'kpi-card'})
                name = soup.new_tag('div', attrs={'class': 'kpi-label'}); name.string = label
                number = soup.new_tag('div', attrs={'class': 'kpi-value'}); number.string = value
                card.append(name); card.append(number); grid.append(card)
            if recorded and recorded['missing_rows']:
                note = soup.new_tag('p'); note.string = f"{recorded['missing_rows']:,} uploaded records lack a usable fraud flag and are excluded from the rate."
                kpis.append(note)
    if not compatible:
        # The saved model targets a different metric/population. Do not display
        # its outputs as projections or explanations of the recorded fraud flag.
        for section in sections:
            if section is not overview and section is not kpis:
                section.decompose()
        notice = soup.new_tag('div', attrs={'class': 'section'})
        card = soup.new_tag('div', attrs={'class': 'card'})
        title = soup.new_tag('div', attrs={'class': 'card-title'}); title.string = 'S2 model results need to be regenerated'
        paragraph = soup.new_tag('p')
        paragraph.string = ('The saved model cannot be verified against this recorded fraud flag and dataset. '
                            'Its previous targets and model results are temporarily hidden to avoid presenting them as fraud counts. '
                            'Rerun the S2 analysis to generate results for this metric.')
        card.append(title); card.append(paragraph); notice.append(card)
        if kpis:
            kpis.insert_after(notice)
        elif soup.main:
            soup.main.append(notice)
    else:
        # Legacy service-order model panels describe regression/R² and can
        # substitute sample metrics; do not apply them to a fraud classifier.
        for section in sections:
            title = section.select_one('.card-title')
            label = title.get_text(' ', strip=True).lower() if title else ''
            if any(term in label for term in ('actual vs predicted', 'prediction accuracy')):
                section.decompose()
    return str(soup)
