"""Canonical recorded KPI population shared by the SXI and agent paths."""
import hashlib
import numpy as np
import pandas as pd
from portal.agents.step1_reporting import _bare, _column, _metric, _number

VERSION = 'canonical-kpi-v2'


def resolve_recorded_kpi(df, code):
    code = str(code).upper()
    if not isinstance(df, pd.DataFrame):
        return None
    # A total across mixed currencies and forecast accuracy require distinct
    # metric definitions; never coerce them into a per-row outcome.
    if code in {'E1', 'G2'}:
        return None
    col, meta, values, binary = _metric(df, code)
    if col is None or not values.notna().any():
        return None
    if code == 'G3':
        buyer_col = _column(df, ['is_buyer', 'is_converted', 'conversion_flag'])
        buyer = _number(df[buyer_col]) if buyer_col else pd.Series(np.nan, index=df.index)
        if (not binary or not buyer_col or not set(buyer.dropna().unique()).issubset({0, 1})
                or ((values == 100) & (buyer != 1)).any()):
            return None
        values = values.where(buyer.eq(1))
    if code == 'S2' and (_bare(col) not in {'is_fraud', 'fraud_flag'} or not binary):
        return None
    valid = values.notna()
    if not valid.any():
        return None
    digest = hashlib.sha256(repr((VERSION, code, str(col), meta.get('unit', ''),
                                  meta.get('direction', 'decreasing'), bool(binary))).encode())
    digest.update(pd.util.hash_pandas_object(values, index=True).to_numpy().tobytes())
    return {'code': code, 'source_column': str(col), 'valid_rows': int(valid.sum()),
            'uploaded_rows': len(df), 'observed': float(values[valid].mean()),
            'unit': meta.get('unit', ''), 'direction': meta.get('direction', 'decreasing'),
            'binary': bool(binary), 'positive_rows': int(values.eq(100).sum()) if binary else None,
            'fingerprint': digest.hexdigest(), 'values': values}


def align_model_target(raw, processed, code):
    """Align only by preserved source positions, or by exact matching rows."""
    metric = resolve_recorded_kpi(raw, code)
    if metric is None:
        return None
    values = metric['values']
    if '_sxi_source_position' in processed:
        pos = pd.to_numeric(processed['_sxi_source_position'], errors='coerce')
        if pos.isna().any() or (pos % 1 != 0).any() or pos.duplicated().any() or not pos.between(0, len(raw)-1).all():
            return None
        aligned = values.iloc[pos.astype(int).to_numpy()].copy()
        aligned.index = processed.index
    elif len(raw) == len(processed):
        candidate = resolve_recorded_kpi(processed, code)
        if candidate is None or candidate['source_column'] != metric['source_column']:
            return None
        raw_values = values.reset_index(drop=True)
        model_values = candidate['values'].reset_index(drop=True)
        if not raw_values.equals(model_values):
            return None
        aligned = model_values.copy(); aligned.index = processed.index
    else:
        return None
    return metric, aligned / 100.0 if metric['binary'] else aligned


def normalize_model_display(data):
    """Use the original KPI population for dashboard totals, not model rows."""
    if not isinstance(data, dict):
        return data
    snapshot = data.get('canonical_kpi') or {}
    if not snapshot.get('fingerprint') or not isinstance(snapshot.get('valid_rows'), int):
        return data
    result = dict(data)
    result['model_dataset_rows'] = result.get('dataset_rows')
    total = snapshot['valid_rows']
    result.update(dataset_rows=f'{total:,}', total_rows=f'{total:,}', total_shipments=f'{total:,}',
                  baseline_kpi=str(snapshot['model_observed']))
    if snapshot.get('binary') and isinstance(snapshot.get('model_positive_rows'), int):
        positive = snapshot['model_positive_rows']
        direction = snapshot.get('model_direction', snapshot.get('direction'))
        # Inverted success flags represent failures; otherwise the configured
        # outcome direction determines which side is adverse.
        bad = positive if direction == 'decreasing' else total - positive
        result.update(delayed_shipments=f'{bad:,}', on_time_shipments=f'{total-bad:,}')
        try:
            target_pct = float(result['optimized_kpi'])
            target_positive = round(total * target_pct / 100)
            result['delta_units'] = abs(target_positive - positive)
        except (KeyError, TypeError, ValueError):
            pass
    return result


def model_matches_recorded_kpi(code, model_data, metric):
    """Whether a saved model describes the same population as the recorded KPI."""
    model = (model_data or {}).get('canonical_kpi') or {}
    expected_invert = bool(metric and metric['binary'] and model.get('model_direction') != metric['direction'])
    expected_observed = (100.0 - metric['observed'] if expected_invert else metric['observed']) if metric else None
    expected_positive = ((metric['valid_rows'] - metric['positive_rows']) if expected_invert else metric['positive_rows']) if metric and metric['binary'] else None
    return bool(metric and str((model_data or {}).get('solution_code', '')).upper() == str(code).upper()
                and model.get('fingerprint') == metric['fingerprint']
                and model.get('source_column') == metric['source_column']
                and (model_data or {}).get('target_col') == metric['source_column']
                and model.get('valid_rows') == metric['valid_rows']
                and model.get('model_inverts_binary_outcome') == expected_invert
                and model.get('model_direction') in {'increasing', 'decreasing'}
                and model.get('model_positive_rows') == expected_positive
                and isinstance(model.get('model_observed'), (int, float))
                and np.isclose(model['model_observed'], expected_observed))


def _load_reconcile_dataset(session_id, uploads_dir, memory_df=None, request_version=None):
    """Load the exact dataset version matching `request_version` (?version=1, ?rerun_v=N, or active working_latest)."""
    from pathlib import Path
    from portal.dashboard_cache import read_csv_cached
    from portal.agents.step1_reporting import load_step1_dataset

    s_clean = "".join(ch for ch in str(session_id or "") if ch.isalnum() or ch in ("_", "-"))
    if uploads_dir and s_clean:
        base = Path(uploads_dir)
        if request_version is not None:
            try:
                from portal.support_agent.history_store import resolve_versioned_file

                snap_ws = resolve_versioned_file(
                    session_id,
                    ["working_snapshot.csv"],
                    int(request_version),
                    uploads_dir=str(uploads_dir),
                )
                if snap_ws and snap_ws.is_file():
                    frame = read_csv_cached(str(snap_ws), low_memory=False)
                    if frame is not None and not frame.empty:
                        return frame
            except Exception:
                pass
        if request_version is None or int(request_version) >= 2:
            work_csv = base / f"eda_{s_clean}" / "working_latest.csv"
            if work_csv.is_file():
                try:
                    frame = read_csv_cached(str(work_csv), low_memory=False)
                    if frame is not None and not frame.empty:
                        return frame
                except Exception:
                    pass
    return load_step1_dataset(session_id, uploads_dir, memory_df)


def reconcile_dashboard_response(response, session_id, code, model_data, uploads_dir, memory_df=None, request_version=None):
    """Prevent old, differently scoped model numbers from masquerading as observations."""
    from bs4 import BeautifulSoup
    from portal.agents.step1_reporting import build_step1_evidence, _render
    if getattr(response, 'status_code', None) != 200 or getattr(response, 'streaming', False):
        return response
    code = str(code).upper()
    if code == 'S2':
        return response  # S2 has its own equivalent reconciliation.
    if code in {'E1', 'G2', 'C1'}:
        return response
    req_ver = request_version
    if req_ver is None and isinstance(model_data, dict):
        ctx_ver = (model_data.get('support_rerun_context') or {}).get('version')
        if str(ctx_ver or '').isdigit():
            req_ver = int(ctx_ver)
    try:
        df = _load_reconcile_dataset(session_id, uploads_dir, memory_df, request_version=req_ver)
        metric = resolve_recorded_kpi(df, code)
    except Exception:
        df, metric = None, None
    if df is None:
        _saved_ck = (model_data or {}).get('canonical_kpi') or {}
        if str((model_data or {}).get('solution_code', '')).upper() == code and (
            _saved_ck.get('valid_rows') or (model_data or {}).get('baseline_kpi') is not None
        ):
            return response
    compatible = model_matches_recorded_kpi(code, model_data, metric)
    if compatible:
        return response
    # Narrative reporting is independent of model/population verification.
    # A report-builder failure must not discard an already verified metric
    # and replace a valid dashboard with an unavailable-data notice.
    try:
        evidence = build_step1_evidence(df, code)
    except Exception:
        evidence = None
    soup = BeautifulSoup(response.content.decode(response.charset or 'utf-8'), 'html.parser')
    main = soup.find('main')
    if main is None:
        main = soup.new_tag('main')
        if soup.body:
            soup.body.clear()
            soup.body.append(main)
        else:
            return response
    # The boot overlay is normally dismissed by a script. Reconciled pages
    # remove scripts below, so remove the overlay as well before returning.
    skeleton = soup.find(id='sxiBootSkeleton')
    if skeleton:
        skeleton.decompose()
    skeleton_styles = soup.find(id='sxiSkeletonStyles')
    if skeleton_styles:
        skeleton_styles.decompose()
    summary = 'No usable recorded KPI was found in the session dataset.'
    if evidence and evidence.get('facts'):
        fact = evidence['facts'][0]
        summary = _render(fact['text'], fact['phrases'])
    for selector in ('.hero-subtitle', '.dashboard-subtitle', '.hero-description'):
        for element in soup.select(selector):
            element.string = summary
    for tag in soup.select('.hero-tag'):
        if tag.get_text(' ', strip=True).lower().startswith('target:'):
            tag.string = 'Recorded metric: ' + str((evidence or {}).get('source_column') or 'unavailable')
    # Old dashboards may contain scripts that overwrite their displayed values.
    # Do not run them when their model target/population cannot be verified.
    for script in soup.find_all('script'):
        script.decompose()
    main.clear()
    section = soup.new_tag('section', attrs={'style': 'padding:20px; margin:18px 0; background:#fff; border:1px solid #dbe3ef; border-radius:14px; color:#0f172a;'})
    heading = soup.new_tag('h2', attrs={'style': 'font-size:18px; margin:0 0 12px;'}); heading.string = f'{code} ? Recorded dataset evidence'
    paragraph = soup.new_tag('p', attrs={'style': 'font-size:14px; line-height:1.6;'}); paragraph.string = summary
    section.append(heading); section.append(paragraph)
    if evidence:
        measurements = evidence.get('measurements') or {}
        if measurements.get('adverse_rows') is not None and measurements.get('valid_rows'):
            count = soup.new_tag('p', attrs={'style': 'font-size:14px; font-weight:700;'})
            count.string = (f"{measurements['adverse_rows']:,} of {measurements['valid_rows']:,} valid records "
                            f"({measurements['adverse_pct']:.2f}%) have the adverse outcome for this KPI.")
            section.append(count)
        financial = evidence.get('financial') or {}
        if financial.get('kind') == 'recorded_revenue_by_currency':
            for group in financial.get('groups', []):
                item = soup.new_tag('p'); item.string = f"{group['currency']} {group['amount']:,.2f} across {group['rows']:,} records"
                section.append(item)
        source = evidence.get('source_column')
        if source:
            detail = soup.new_tag('p', attrs={'style': 'font-size:12px; color:#64748b;'})
            detail.string = f'Source column: {source}. Values are based on the same session dataset as the agent investigation.'
            section.append(detail)
    notice = soup.new_tag('div', attrs={'style': 'margin-top:16px; padding:14px; background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px;'})
    from portal.sxi_engine import get_solution_config
    cfg = get_solution_config(code) or {}
    units = {'$': 'usd', 'usd': 'usd', '%': '%', 'days': 'days', 'day': 'days'}
    model_unit = str(cfg.get('kpi_unit', '')).strip().lower()
    recorded_unit = str((metric or {}).get('unit', '')).strip().lower()
    needs_review = (metric is None or units.get(model_unit, model_unit) != units.get(recorded_unit, recorded_unit))
    next_step = ('The model and recorded KPI definitions need review before comparable results can be generated.'
                 if needs_review else 'The dataset needs reprocessing and this solution needs a new model run.')
    notice.string = ('The saved model results cannot be verified against this metric and dataset population. '
                     'They are hidden to prevent misleading comparisons. ' + next_step)
    section.append(notice); main.append(section)
    response.content = str(soup).encode(response.charset or 'utf-8')
    return response
