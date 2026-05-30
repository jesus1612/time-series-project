"""Shiny app entry point: TSLib time series analysis wizard."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging
import time
import traceback
from pathlib import Path

from shiny import App, ui, reactive, render

_APP_STATIC = Path(__file__).resolve().parent / "static"

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
from components.stepper import StepperComponent
from components.layout import (
    create_app_layout,
    create_data_table,
    create_metric_card,
    create_dual_route_metric_card,
    create_form_group,
    create_file_upload_area,
)
from features.upload.ui import render_upload_ui
from features.visualization.ui import render_visualization_ui
from features.model_selection.ui import render_model_selection_ui
from features.results.ui import render_results_ui
from features.benchmark.ui import render_benchmark_ui
from features.benchmark.server import register_benchmark_server

from services.tslib_service import TSLibService, run_with_recorded_warnings
from services.chunked_ingestion import (
    inspect_csv_path,
    load_value_column_tail,
    validate_value_column_by_chunks,
)
from services.evaluation_plots import (
    plot_residual_acf_plotly,
    plot_residual_hist_qq_plotly,
    plot_residuals_plotly,
    plot_standardized_residuals_plotly,
)
from config_limits import HEAVY_LOCAL_FILE_MAX_BYTES, MAX_UPLOAD_FILE_BYTES
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
from shinywidgets import render_plotly, output_widget


def _forecast_seq_len(seq: Any) -> int:
    """Length of a forecast sequence without bool(ndarray) (numpy-safe)."""
    if seq is None:
        return 0
    if isinstance(seq, np.ndarray):
        return int(seq.size)
    try:
        return len(seq)
    except TypeError:
        return 0


def _has_forecast_values(d: Optional[Dict[str, Any]], key: str = "forecast") -> bool:
    """True if d has a non-empty forecast field (safe when values are numpy arrays)."""
    if not d:
        return False
    return _forecast_seq_len(d.get(key)) > 0


def _as_forecast_array(d: Optional[Dict[str, Any]], key: str = "forecast") -> np.ndarray:
    """Forecast values as 1-D float array; empty if missing (avoids `arr or []`)."""
    if not d:
        return np.array([], dtype=float)
    v = d.get(key)
    if v is None:
        return np.array([], dtype=float)
    return np.asarray(v, dtype=float).ravel()


def _sort_dataframe_by_date_column(
    df: pd.DataFrame,
    date_col: Optional[str],
) -> pd.DataFrame:
    """Chronological row order when a date column is selected; otherwise original order."""
    if not date_col or date_col == "(Ninguna)" or date_col not in df.columns:
        return df
    out = df.copy()
    out["_tslib_sort_dt"] = pd.to_datetime(out[date_col], errors="coerce")
    return out.sort_values("_tslib_sort_dt", na_position="last").drop(
        columns=["_tslib_sort_dt"]
    )


def _normalize_model_type(raw: Any) -> Optional[str]:
    """Map model_type input to a concrete model id or None (placeholder / unknown)."""
    if raw is None or raw == "" or raw == "__none__":
        return None
    if raw in ("AR", "MA", "ARMA", "ARIMA", "SARIMA"):
        return raw
    return None


def _effective_model_type_display(raw: Any, stored_model: Any) -> Optional[str]:
    """Resolve model for UI copy; prefer live input. If user picked placeholder, do not use stale state."""
    mt = _normalize_model_type(raw)
    if mt is not None:
        return mt
    if raw is None:
        return _normalize_model_type(stored_model)
    return None


def _pct_abs_parallel_vs_linear(v_lineal: float, v_par: float) -> float:
    """Absolute relative deviation of parallel vs linear: 100 * |P - L| / |L|."""
    denom = max(abs(float(v_lineal)), 1e-12)
    return 100.0 * abs(float(v_par) - float(v_lineal)) / denom


def _plotly_forecast_layout(fig: go.Figure, title: str, *, yaxis_title: str = "Valor") -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#1a1a1a",
        plot_bgcolor="#2d2d2d",
        font=dict(color="#ececec", size=12),
        title=dict(text=title, x=0.5),
        xaxis=dict(title="Tiempo", gridcolor="#444444"),
        yaxis=dict(title=yaxis_title, gridcolor="#444444"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        dragmode="zoom",
        margin=dict(l=50, r=24, t=56, b=40),
    )
    return fig


def _plotly_empty_fig(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(color="#aaa", size=14),
    )
    fig.update_layout(template="plotly_dark", paper_bgcolor="#1a1a1a", plot_bgcolor="#2d2d2d", xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


STEPS = [
    {
        "title": "📁 Carga de datos",
        "description": "Sube y configura tu serie temporal"
    },
    {
        "title": "📊 Exploración",
        "description": "Explora y analiza los datos"
    },
    {
        "title": "⚙️ Modelo y ejecución",
        "description": "Configura el modelo y ejecuta el análisis"
    },
    {
        "title": "📈 Resultados",
        "description": "Revisa métricas y predicciones"
    }
]

stepper = StepperComponent(STEPS)

app_ui = ui.page_fluid(
    ui.tags.head(
        ui.tags.link(
            rel="stylesheet",
            href=(
                "https://fonts.googleapis.com/css2?"
                "family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400"
                "&family=Playfair+Display:wght@400;600;700;800"
                "&family=JetBrains+Mono:wght@400;500"
                "&display=swap"
            ),
        ),
        ui.include_css(_APP_STATIC / "styles.css"),
        ui.tags.script(
            """
            Shiny.addCustomMessageHandler("update_preview", function(message) {
              const placeholder = document.getElementById("data_preview_placeholder");
              const content = document.getElementById("data_preview_content");
              if (placeholder && content) {
                placeholder.style.display = "none";
                content.classList.remove("d-none");
                content.classList.add("d-block");
                const rowCount = document.getElementById("row_count");
                const colCount = document.getElementById("col_count");
                const fileSize = document.getElementById("file_size");
                if (rowCount) rowCount.textContent = "Filas: " + message.rows;
                if (colCount) colCount.textContent = "Columnas: " + message.columns;
                if (fileSize) fileSize.textContent = "Tamaño: " + message.size;
              }
            });
            """
        ),
    ),

    # Main app layout with Navbar
    ui.page_navbar(
        ui.nav_panel("🧪 Asistente de Análisis", 
            create_app_layout(
                title="Análisis de Series de Tiempo",
                subtitle="Análisis avanzado con modelos de series temporales"
            ),
            ui.output_ui("stepper_navigation"),
            ui.div(
                ui.output_ui("step_content"),
                class_="container-fluid"
            )
        ),
        ui.nav_panel(
            "Series temporales paralelas",
            create_app_layout(
                title="Series temporales paralelas",
                subtitle="Benchmark y comparativas ARIMA",
            ),
            ui.div(
                render_benchmark_ui(),
                class_="container-fluid mt-4"
            )
        ),
        title="Series temporales paralelas",
        bg="var(--bg)",
        inverse=True,
    )
)

def server(input, output, session):
    """Server logic with reactive event handling."""
    app_state = reactive.Value({
        "current_step": 0,
        "data_loaded": False,
        "data_validated": False,
        "uploaded_data": None,
        "value_column": None,
        "date_column": None,
        "model_type": None,
        "model_config": {},
        "fitted_model": None,
        "forecast_results": None,
        "parallel_workflow": None,
        "sequential_workflow": None,
        "parallel_forecast_results": None,
        "analysis_complete": False,
        "execution_log": [],
        "exploratory_analysis": None,
        "auto_select": True,
        "execution_metadata": {},
        "runtime_warnings": [],
        # Benchmark specific state
        "bench_status": "idle",
        "bench_plot": None,
        "bench_results": None,
        "bench_error": None,
        "arima_bench_status": "idle",
        "arima_bench_error": None,
        "arima_bench_perf_fig": None,
        "arima_bench_acc_fig": None,
        "arima_bench_summary": None,
        # Unified benchmark tab (fb_*)
        "fb_status": "idle",
        "fb_error": None,
        "fb_perf_time_fig": None,
        "fb_perf_speedup_fig": None,
        "fb_acc_fig": None,
        "fb_diag_fig": None,
        "fb_horizon_fig": None,
        "fb_elbow_fig": None,
        "fb_summary_text": None,
        # Large local CSV (chunked validation / tail modeling)
        "data_source_mode": "upload",
        "data_path": None,
        "chunk_validation_report": None,
        "heavy_modeling_rows": 50_000,
        "last_modeling_value_vector": None,
    })
    uploaded_dataframe = reactive.Value(None)
    
    # Register benchmark server logic
    register_benchmark_server(input, output, session, app_state)
    
    # Initialize TSLib service
    tslib_service = TSLibService()

    def _historical_series_for_results_plots(state: dict, df: Optional[pd.DataFrame], value_col: Optional[str]) -> np.ndarray:
        """Use the same value vector as the last model fit (upload = full column; local_csv = tail window)."""
        vec = state.get("last_modeling_value_vector")
        if vec is not None:
            return np.asarray(vec, dtype=float).ravel()
        if df is None or value_col is None:
            return np.array([], dtype=float)
        dfw = _sort_dataframe_by_date_column(df, state.get("date_column"))
        if pd.api.types.is_numeric_dtype(dfw[value_col]):
            v = dfw[value_col].values
        else:
            v = tslib_service.convert_to_numeric(dfw, value_col).values
        return np.asarray(v, dtype=float).ravel()

    # ARIMA comparison colors: lineal = verde, paralelo = rosa (aligned with métricas duales)
    _COL_ARIMA_LINEAL = "#00d4aa"
    _COL_ARIMA_PARALELO = "#e879a8"

    def _style_forecast_axes(ax, fig):
        ax.grid(True, alpha=0.3)
        ax.set_facecolor("#2d2d2d")
        fig.patch.set_facecolor("#1a1a1a")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for s in ("bottom", "left"):
            ax.spines[s].set_color("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def _figure_arima_lineal_vs_paralelo_plotly() -> go.Figure:
        """Histórico + pronóstico statsmodels + pronóstico workflow Spark (Plotly: zoom, pan)."""
        state = app_state.get()
        df = uploaded_dataframe.get()
        value_col = state.get("value_column")
        forecast_results = state.get("forecast_results") or {}
        parallel_forecast_results = state.get("parallel_forecast_results") or {}
        if not state.get("analysis_complete") or value_col is None:
            return _plotly_empty_fig("Ejecuta el análisis primero")
        if state.get("last_modeling_value_vector") is None and df is None:
            return _plotly_empty_fig("Ejecuta el análisis primero")

        historical = _historical_series_for_results_plots(state, df, value_col)

        fc_lin = np.asarray(forecast_results.get("forecast", []), dtype=float).ravel()
        fc_par = np.asarray(parallel_forecast_results.get("forecast", []), dtype=float).ravel()
        lo_l = forecast_results.get("lower_bound")
        up_l = forecast_results.get("upper_bound")
        lo_p = parallel_forecast_results.get("lower_bound")
        up_p = parallel_forecast_results.get("upper_bound")

        n_hist = len(historical)
        n_lin = len(fc_lin)
        n_par = len(fc_par)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(n_hist)),
                y=historical.tolist(),
                mode="lines",
                name="Histórico",
                line=dict(color="#00d4aa", width=1.5),
            )
        )
        if n_lin:
            x_lin = list(range(n_hist, n_hist + n_lin))
            lo_a = np.asarray(lo_l, dtype=float).ravel() if lo_l is not None else None
            up_a = np.asarray(up_l, dtype=float).ravel() if up_l is not None else None
            if lo_a is not None and up_a is not None and len(lo_a) >= n_lin and len(up_a) >= n_lin:
                fig.add_trace(
                    go.Scatter(
                        x=x_lin + x_lin[::-1],
                        y=lo_a[:n_lin].tolist() + up_a[:n_lin][::-1].tolist(),
                        fill="toself",
                        fillcolor="rgba(0,212,170,0.15)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="IC 95% tradicional",
                        showlegend=True,
                        hoverinfo="skip",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=x_lin,
                    y=fc_lin.tolist(),
                    mode="lines",
                    name="Pronóstico tradicional (auto_arima)",
                    line=dict(color=_COL_ARIMA_LINEAL, width=2, dash="dash"),
                )
            )
        if n_par:
            x_par = list(range(n_hist, n_hist + n_par))
            lo_b = np.asarray(lo_p, dtype=float).ravel() if lo_p is not None else None
            up_b = np.asarray(up_p, dtype=float).ravel() if up_p is not None else None
            if lo_b is not None and up_b is not None and len(lo_b) >= n_par and len(up_b) >= n_par:
                fig.add_trace(
                    go.Scatter(
                        x=x_par + x_par[::-1],
                        y=lo_b[:n_par].tolist() + up_b[:n_par][::-1].tolist(),
                        fill="toself",
                        fillcolor="rgba(232,121,168,0.15)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="IC 95% paralelo",
                        showlegend=True,
                        hoverinfo="skip",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=x_par,
                    y=fc_par.tolist(),
                    mode="lines",
                    name="Pronóstico paralelo",
                    line=dict(color=_COL_ARIMA_PARALELO, width=2, dash="dash"),
                )
            )
        return _plotly_forecast_layout(fig, "Pronóstico: tradicional (verde) vs paralelo (rosa)")

    # Stepper header renderer
    @render.ui
    def stepper_header():
        """Render stepper header reactively"""
        current_step = app_state.get()["current_step"]
        return ui.div(
            ui.div(
                ui.tags.h2(
                    STEPS[current_step]["title"],
                    class_="stepper-title"
                ),
                ui.div(
                    f"Paso {current_step + 1} de {len(STEPS)}",
                    class_="stepper-progress"
                ),
                ui.output_ui("spark_status_header_ui"),
                class_="stepper-header"
            ),
            class_="stepper-container"
        )

    @render.ui
    def spark_status_header_ui():
        """Mini status badge for Spark availability in header."""
        state = app_state.get()
        try:
            raw = input.model_type() if hasattr(input, "model_type") else None
        except Exception:
            raw = None
        model_type = _effective_model_type_display(raw, state.get("model_type"))
        if model_type not in ["AR", "MA", "ARMA", "ARIMA", "SARIMA"]:
            return ui.div()
        status = tslib_service.get_spark_parallel_status(model_type=model_type)
        cls = "status-success" if status.get("available") else "status-warning"
        text = "Spark paralelo: disponible" if status.get("available") else "Spark paralelo: no disponible"
        return ui.div(text, class_=f"status-indicator {cls}")
    
    # Stepper navigation renderer
    @render.ui
    def stepper_navigation():
        """Render stepper navigation reactively"""
        current_step = app_state.get()["current_step"]
        state = app_state.get()
        
        # Check if we can proceed to next step
        can_proceed = validate_current_step(current_step, state)
        
        # Previous button
        prev_button = None
        if current_step > 0:
            prev_button = ui.input_action_button(
                "prev_step",
                "← Anterior",
                class_="btn btn-secondary"
            )
        
        # Next button
        next_button = None
        if current_step < len(STEPS) - 1:
            if can_proceed:
                next_button = ui.input_action_button(
                    "next_step",
                    "Siguiente →",
                    class_="btn btn-primary"
                )
            else:
                # Disabled button - use HTML button with disabled attribute
                next_button = ui.tags.button(
                    "Siguiente →",
                    type="button",
                    class_="btn btn-primary",
                    disabled=True,
                    title="Completa los requisitos del paso actual para continuar"
                )
        
        return ui.div(
            ui.div(
                prev_button if prev_button else ui.div(),
                class_="d-flex"
            ),
            ui.div(
                next_button if next_button else ui.div(),
                class_="d-flex"
            ),
            class_="stepper-navigation"
        )
    
    # Step content renderer
    @render.ui
    def step_content():
        """Render content for current step"""
        current_step = app_state.get()["current_step"]
        state = app_state.get()
        
        if current_step == 0:
            try:
                inp_mode = input.data_source_mode()
            except Exception:
                inp_mode = None
            stored_mode = state.get("data_source_mode", "upload")
            if inp_mode in ("upload", "local_csv"):
                mode_sel = inp_mode
            elif stored_mode in ("upload", "local_csv"):
                mode_sel = stored_mode
            else:
                mode_sel = "upload"
            return render_upload_ui(selected_data_source_mode=mode_sel)
        elif current_step == 1:
            return render_visualization_ui()
        elif current_step == 2:
            auto_select_value = state.get("auto_select", True)
            return render_model_selection_ui(
                auto_select_value=auto_select_value,
                selected_model_type=state.get("model_type"),
            )
        elif current_step == 3:
            return render_results_ui()
        else:
            return ui.div("Paso no válido", class_="alert alert-danger")
    
    @render.ui
    def upload_area_ui():
        """Render upload area only when no data is loaded"""
        state = app_state.get()
        try:
            mode = input.data_source_mode()
        except Exception:
            mode = state.get("data_source_mode", "upload")
        if mode == "local_csv":
            return ui.div(
                ui.tags.p(
                    "En modo CSV grande usa el selector de archivo debajo o la ruta manual; "
                    "esta zona es solo para el modo «Subir archivo».",
                    class_="text-muted",
                ),
                class_="mt-2",
            )
        if state.get("data_loaded"):
            return ui.div()
        
        return ui.div(
            create_file_upload_area(
                input_id="file_upload",
                accept=".csv,.xlsx,.xls"
            ),
            ui.div(
                ui.tags.p("Formatos soportados CSV, Excel (.xlsx, .xls)", class_="text-muted"),
                class_="mt-2"
            )
        )

    @render.ui
    def heavy_local_path_ui():
        """Path + scan controls for large local CSV mode."""
        try:
            mode = input.data_source_mode()
        except Exception:
            mode = "upload"
        if mode != "local_csv":
            return ui.div()
        state = app_state.get()
        n_tail = int(state.get("heavy_modeling_rows", 50_000))
        lim_gb = HEAVY_LOCAL_FILE_MAX_BYTES / (1024 * 1024 * 1024)
        return ui.div(
            ui.tags.h5("CSV en disco (este equipo)", class_="mt-3"),
            ui.tags.p(
                "Puedes elegir el archivo con el Finder (abre el diálogo del sistema). "
                "Eso copia el archivo al temporal del servidor; para CSV muy grandes sin copia extra, "
                "usa la ruta absoluta manual y «Escanear CSV».",
                class_="text-muted small mb-2",
            ),
            create_form_group(
                label="Seleccionar archivo .csv",
                control=create_file_upload_area(
                    input_id="heavy_local_file",
                    accept=".csv",
                ),
                help_text=(
                    f"Misma máquina que ejecuta Shiny. Tamaño máximo en este modo: ~{lim_gb:.0f} GB "
                    "(copia vía navegador)."
                ),
            ),
            create_form_group(
                label="O bien: ruta absoluta al archivo .csv",
                control=ui.input_text(
                    "heavy_local_path",
                    "",
                    value="",
                    placeholder="/Users/tu_usuario/datos/serie_grande.csv",
                ),
                help_text="Sin copia por navegador; el proceso lee directamente desde disco.",
            ),
            create_form_group(
                label="Filas para modelado (cola de la serie)",
                control=ui.input_numeric(
                    "heavy_modeling_rows",
                    "",
                    value=n_tail,
                    min=1000,
                    max=5_000_000,
                ),
                help_text="Tras validar, el ajuste usa solo las últimas N observaciones numéricas de la columna de valores.",
            ),
            ui.input_action_button("heavy_scan_csv", "Escanear CSV", class_="btn btn-secondary"),
            class_="mb-2",
        )
    
    @render.ui
    def data_preview_ui():
        """Render data preview after upload"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        
        if df is None:
            return ui.div(
                ui.tags.p("No hay datos cargados", class_="text-muted text-center"),
                class_="data-preview-empty"
            )
        
        preview_df = df.head(10)
        table = create_data_table(
            preview_df.to_numpy().tolist(),
            headers=list(preview_df.columns)
        )
        file_info = state.get("uploaded_data") or {}
        file_size_kb = None
        if file_info and file_info.get("size") is not None:
            file_size_kb = f"{file_info['size'] / 1024:.1f} KB"
        row_display = file_info.get("row_count_display")
        if row_display is None:
            row_display = str(file_info.get("rows", "0"))
        
        return ui.div(
            (
                ui.div(
                    ui.tags.span(
                        "Fuente: CSV local (muestra + validación por bloques)"
                        if state.get("data_source_mode") == "local_csv"
                        else "Fuente: archivo subido",
                        class_="badge bg-secondary mb-2",
                    )
                )
                if state.get("data_loaded")
                else ui.div()
            ),
            ui.div(
                # Summary cards aligned at the same level
                create_metric_card(
                    row_display,
                    "Filas",
                    "🧾",
                ),
                create_metric_card(
                    f"{file_info.get('columns', '0')}", 
                    "Columnas", 
                    "📊"
                ),
                create_metric_card(
                    f"{file_size_kb if file_size_kb else '—'}", 
                    "Tamaño", 
                    "💾"
                ),
                class_="metrics-grid"
            ),
            ui.div(
                ui.tags.h5("Vista previa de datos"),
                class_="mt-2"
            ),
            ui.div(
                table,
                class_="table-preview"
            ),
            class_="data-preview-content"
        )
    
    @render.ui
    def date_column_select():
        """Render date column select with state hydration to avoid resets"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        
        if df is None:
            return ui.div()
        
        all_cols = list(df.columns)
        
        # Get current value from state
        current = state.get("date_column")
        
        # If input already has a value (during same session), prefer it
        try:
            current_input = input.date_column() if hasattr(input, 'date_column') else None
        except Exception:
            current_input = None
        
        # Detect datetime column for default
        datetime_col = tslib_service.detect_datetime_column(df)
        default_value = datetime_col if datetime_col else "(Ninguna)"
        
        # Use current input, then state, then default
        selected_value = current_input or (current if current else default_value)
        
        return ui.input_select(
            "date_column",
            "",
            choices=["(Ninguna)"] + all_cols,
            selected=selected_value
        )
    
    @render.ui
    def value_column_select():
        """Render value column select with state hydration to avoid resets"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        
        if df is None:
            return ui.div()
        
        # Get numeric columns
        numeric_cols = tslib_service.get_numeric_columns(df)
        
        if not numeric_cols:
            return ui.div()
        
        # Get current value from state
        current = state.get("value_column")
        
        # If input already has a value (during same session), prefer it
        try:
            current_input = input.value_column() if hasattr(input, 'value_column') else None
        except Exception:
            current_input = None
        
        # Default to first numeric column
        default_value = numeric_cols[0] if numeric_cols else None
        
        # Use current input, then state, then default
        selected_value = current_input or (current if current else default_value)
        
        return ui.input_select(
            "value_column",
            "",
            choices=numeric_cols,
            selected=selected_value
        )
    
    @render.ui
    def column_selection_ui():
        """Render column selection UI after data is loaded"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        
        if df is None:
            return ui.div()
        
        # Get numeric columns
        numeric_cols = tslib_service.get_numeric_columns(df)
        
        if not numeric_cols:
            return ui.div(
                ui.tags.p("⚠️ No se encontraron columnas numéricas en el archivo", class_="text-warning"),
                class_="mt-3"
            )
        
        return ui.div(
            ui.tags.h5("Configuración de columnas:", class_="mt-4"),
            ui.tags.p(
                "Al tener archivo cargado y ambas columnas elegidas (fecha puede ser «Ninguna»), "
                "se valida la serie al cambiar los selectores. Si es correcta, usa «Siguiente» "
                "para ir a Exploración. "
                + (
                    "En modo CSV grande la validación de la columna de valores recorre todo el archivo por bloques."
                    if state.get("data_source_mode") == "local_csv"
                    else "Con archivo subido, TSLib valida el vector completo en memoria."
                ),
                class_="text-muted small",
            ),
            ui.div(
                ui.div(
                    create_form_group(
                        label="Columna de Fecha/Tiempo",
                        control=ui.output_ui("date_column_select"),
                        help_text="Columna para el eje X en gráficos"
                    ),
                    class_="col-md-6"
                ),
                ui.div(
                    create_form_group(
                        label="Columna de Valores",
                        control=ui.output_ui("value_column_select"),
                        help_text="Selecciona la columna con los valores de la serie temporal"
                    ),
                    class_="col-md-6"
                ),
                class_="row"
            ),
            ui.output_ui("validation_results_ui"),
            class_="mt-3"
        )
    
    @render.ui
    def validation_results_ui():
        """Show validation results"""
        state = app_state.get()
        validation = state.get("validation_report", {})
        
        if not validation:
            return ui.div()
        
        messages = validation.get("messages", [])
        warnings = validation.get("warnings", [])
        runtime_warnings = validation.get("runtime_warnings", []) or []
        is_valid = validation.get("valid", False)

        result_class = "status-success" if is_valid else "status-warning"

        return ui.div(
            ui.div(
                *[ui.div(msg, class_=f"status-indicator {result_class}") for msg in messages],
                *[ui.div(f"⚠️ {warn}", class_="status-indicator status-warning") for warn in warnings],
                *(
                    [
                        ui.tags.h6("Avisos del motor (Python / librerías)", class_="mt-3 mb-2"),
                        *[
                            ui.div(f"⚠ {rw}", class_="status-indicator status-warning")
                            for rw in runtime_warnings
                        ],
                    ]
                    if runtime_warnings
                    else []
                ),
                class_="mt-3"
            ),
        )
    
    # Visualization renders
    @render.plot
    def time_series_plot():
        """Render time series plot"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        value_col = state.get("value_column")
        date_col = state.get("date_column")
        
        if df is None or value_col is None:
            # Return empty plot
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.text(0.5, 0.5, 'Carga datos primero', ha='center', va='center')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return fig

        plot_df = _sort_dataframe_by_date_column(df, date_col)
        
        # Convert to numeric if needed
        if pd.api.types.is_numeric_dtype(plot_df[value_col]):
            y_values = plot_df[value_col]
        else:
            y_values = tslib_service.convert_to_numeric(plot_df, value_col)
        
        # Handle missing values for plotting (forward fill)
        y_values_plot = y_values.copy()
        if y_values_plot.isna().any():
            # Use interpolation for missing values
            mask = y_values_plot.isna()
            if mask.any() and not mask.all():
                indices = np.arange(len(y_values_plot))
                y_values_plot[mask] = np.interp(indices[mask], indices[~mask], y_values_plot[~mask])
            else:
                y_values_plot = y_values_plot.fillna(0)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        
        if date_col and date_col != "(Ninguna)" and date_col in plot_df.columns:
            x = pd.to_datetime(plot_df[date_col], errors='coerce')
            ax.plot(x, y_values_plot, linewidth=1.5, color='#00d4aa')
            ax.set_xlabel('Fecha')
        else:
            ax.plot(y_values_plot, linewidth=1.5, color='#00d4aa')
            ax.set_xlabel('Índice')
        
        ax.set_ylabel(value_col)
        ax.set_title('Serie Temporal', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#2d2d2d')
        fig.patch.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    @render.ui
    def statistics_cards():
        """Render statistics cards"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        value_col = state.get("value_column")
        
        if df is None or value_col is None:
            return ui.div(
                ui.tags.p("Selecciona una columna de valores primero", class_="text-muted"),
            )
        
        # Convert to numeric if needed
        if pd.api.types.is_numeric_dtype(df[value_col]):
            data = df[value_col].values
        else:
            data = tslib_service.convert_to_numeric(df, value_col).values
        
        # Handle missing values (stats function already handles NaN)
        stats = tslib_service.calculate_basic_stats(data)
        
        return ui.div(
            create_metric_card(f"{stats['mean']:.2f}", "Media", "📊"),
            create_metric_card(f"{stats['std']:.2f}", "Desv. Estándar", "📏"),
            create_metric_card(f"{stats['min']:.2f}", "Mínimo", "⬇️"),
            create_metric_card(f"{stats['max']:.2f}", "Máximo", "⬆️"),
            class_="metrics-grid"
        )
    
    @render.plot
    def acf_plot():
        """Render ACF plot"""
        state = app_state.get()
        analysis = state.get("exploratory_analysis")
        
        if analysis is None:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(
                0.5,
                0.5,
                'Exploración no disponible\n(revisa el paso de carga)',
                ha='center',
                va='center',
                color='white',
            )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_facecolor('#2d2d2d')
            fig.patch.set_facecolor('#1a1a1a')
            return fig
        
        acf_values = analysis.get("acf", [])
        
        # Check if ACF values are empty or invalid
        if not acf_values or len(acf_values) == 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, 'ACF no disponible\n(puede requerir más datos)', 
                   ha='center', va='center', color='white')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_facecolor('#2d2d2d')
            fig.patch.set_facecolor('#1a1a1a')
            return fig
        
        fig, ax = plt.subplots(figsize=(6, 3))
        
        # Get data length from state for confidence intervals
        df = uploaded_dataframe.get()
        value_col = state.get("value_column")
        n_obs = len(df[value_col]) if df is not None and value_col else 100
        
        ax.stem(range(len(acf_values)), acf_values, linefmt='#00d4aa', markerfmt='o', basefmt=' ')
        ax.axhline(y=0, color='white', linestyle='-', linewidth=0.5)
        
        # Add confidence intervals if we have enough data
        if n_obs > 0:
            conf_level = 1.96 / np.sqrt(n_obs)
            ax.axhline(y=conf_level, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.axhline(y=-conf_level, color='red', linestyle='--', linewidth=1, alpha=0.7)
        
        ax.set_xlabel('Lag')
        ax.set_ylabel('ACF')
        ax.set_title('Autocorrelación (ACF)', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#2d2d2d')
        fig.patch.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    @render.plot
    def pacf_plot():
        """Render PACF plot"""
        state = app_state.get()
        analysis = state.get("exploratory_analysis")
        
        if analysis is None:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(
                0.5,
                0.5,
                'Exploración no disponible\n(revisa el paso de carga)',
                ha='center',
                va='center',
                color='white',
            )
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_facecolor('#2d2d2d')
            fig.patch.set_facecolor('#1a1a1a')
            return fig
        
        pacf_values = analysis.get("pacf", [])
        
        # Check if PACF values are empty or invalid
        if not pacf_values or len(pacf_values) == 0:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.text(0.5, 0.5, 'PACF no disponible\n(puede requerir más datos)', 
                   ha='center', va='center', color='white')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            ax.set_facecolor('#2d2d2d')
            fig.patch.set_facecolor('#1a1a1a')
            return fig
        
        fig, ax = plt.subplots(figsize=(6, 3))
        
        # Get data length from state for confidence intervals
        df = uploaded_dataframe.get()
        value_col = state.get("value_column")
        n_obs = len(df[value_col]) if df is not None and value_col else 100
        
        ax.stem(range(len(pacf_values)), pacf_values, linefmt='#0099cc', markerfmt='o', basefmt=' ')
        ax.axhline(y=0, color='white', linestyle='-', linewidth=0.5)
        
        # Add confidence intervals if we have enough data
        if n_obs > 0:
            conf_level = 1.96 / np.sqrt(n_obs)
            ax.axhline(y=conf_level, color='red', linestyle='--', linewidth=1, alpha=0.7)
            ax.axhline(y=-conf_level, color='red', linestyle='--', linewidth=1, alpha=0.7)
        
        ax.set_xlabel('Lag')
        ax.set_ylabel('PACF')
        ax.set_title('Autocorrelación Parcial (PACF)', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#2d2d2d')
        fig.patch.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        ax.spines['bottom'].set_color('white')
        ax.spines['left'].set_color('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    @render.ui
    def acf_pacf_debug():
        """Placeholder for ACF/PACF debug readout (optional)."""
        return ui.div()

    @render.ui
    def exploration_notes_ui():
        """Short hint; exploratory detail is in plots and statistics (no heuristic text banners)."""
        state = app_state.get()
        validation = state.get("validation_report", {}) or {}
        analysis = state.get("exploratory_analysis", {}) or {}

        if not validation and not analysis:
            return ui.tags.p(
                "Tras elegir fecha y valores, el análisis exploratorio se genera solo si los datos son válidos.",
                class_="text-muted",
            )

        return ui.tags.p(
            "Usa la serie, estadísticas y ACF/PACF de esta pantalla para interpretar la estructura.",
            class_="text-muted",
        )

    # Model selection renders
    @render.ui
    def model_description():
        """Show model description based on selection"""
        try:
            raw = input.model_type() if hasattr(input, "model_type") else None
        except Exception:
            raw = None
        model_type = _effective_model_type_display(raw, app_state.get().get("model_type"))

        descriptions = {
            "AR": "Modelo Autoregresivo: El valor actual depende de valores pasados. Útil para series con persistencia.",
            "MA": "Media Móvil: El valor actual depende de errores pasados. Útil para modelar shocks transitorios.",
            "ARMA": "Combinación AR + MA: Para series estacionarias con estructura compleja.",
            "ARIMA": "ARMA Integrado: Incluye diferenciación para series no estacionarias con tendencia.",
            "SARIMA": "ARIMA Estacional: Añade componentes estacionales (P,D,Q) y periodo m para ciclos repetitivos.",
        }

        if model_type is None:
            text = "Selecciona primero un tipo de modelo para ver una descripción breve."
        else:
            text = descriptions.get(model_type, "")

        return ui.div(
            ui.tags.p(text, class_="text-muted"),
            class_="mt-2 model-description",
        )
    
    @render.ui
    def manual_parameters_ui():
        """Show manual parameter inputs based on model type and auto_select"""
        auto_select = input.auto_select() if hasattr(input, 'auto_select') else True

        try:
            raw = input.model_type() if hasattr(input, "model_type") else None
        except Exception:
            raw = None
        model_type = _effective_model_type_display(raw, app_state.get().get("model_type"))

        if model_type is None:
            return ui.div(
                ui.tags.p(
                    "Selecciona primero un tipo de modelo; entonces podrás afinar órdenes (p, d, q) si desactivas la selección automática.",
                    class_="text-muted",
                ),
                class_="mb-3",
            )

        if auto_select:
            return ui.div(
                ui.tags.p(
                    "Los parámetros se seleccionarán automáticamente para el modelo elegido.",
                    class_="text-muted",
                ),
                class_="mb-3",
            )
        
        if model_type == "AR":
            return ui.div(
                create_form_group(
                    label="Orden AR (p)",
                    control=ui.input_numeric("p_order", "", value=1, min=0, max=10),
                    help_text="Número de términos autorregresivos"
                ),
                class_="mb-3"
            )
        elif model_type == "MA":
            return ui.div(
                create_form_group(
                    label="Orden MA (q)",
                    control=ui.input_numeric("q_order", "", value=1, min=0, max=10),
                    help_text="Número de términos de media móvil"
                ),
                class_="mb-3"
            )
        elif model_type == "ARMA":
            return ui.div(
                ui.div(
                    create_form_group(
                        label="Orden AR (p)",
                        control=ui.input_numeric("p_order", "", value=1, min=0, max=10),
                        help_text="Términos autorregresivos"
                    ),
                    class_="col-md-6"
                ),
                ui.div(
                    create_form_group(
                        label="Orden MA (q)",
                        control=ui.input_numeric("q_order", "", value=1, min=0, max=10),
                        help_text="Términos de media móvil"
                    ),
                    class_="col-md-6"
                ),
                class_="row mb-3"
            )
        elif model_type == "ARIMA":
            return ui.div(
                ui.div(
                    create_form_group(
                        label="Orden AR (p)",
                        control=ui.input_numeric("p_order", "", value=1, min=0, max=10),
                        help_text="Términos autorregresivos"
                    ),
                    class_="col-md-4"
                ),
                ui.div(
                    create_form_group(
                        label="Diferenciación (d)",
                        control=ui.input_numeric("d_order", "", value=1, min=0, max=3),
                        help_text="Orden de diferenciación"
                    ),
                    class_="col-md-4"
                ),
                ui.div(
                    create_form_group(
                        label="Orden MA (q)",
                        control=ui.input_numeric("q_order", "", value=1, min=0, max=10),
                        help_text="Términos de media móvil"
                    ),
                    class_="col-md-4"
                ),
                class_="row mb-3"
            )
        elif model_type == "SARIMA":
            return ui.div(
                ui.div(
                    create_form_group(
                        label="Periodo estacional (m)",
                        control=ui.input_numeric("m_order", "", value=12, min=2, max=365),
                        help_text="Longitud del ciclo estacional (p. ej. 12 mensual, 7 semanal)"
                    ),
                    class_="col-md-12 mb-3"
                ),
                ui.div(
                    create_form_group(
                        label="Orden AR (p)",
                        control=ui.input_numeric("p_order", "", value=1, min=0, max=10),
                        help_text="Términos autorregresivos"
                    ),
                    class_="col-md-3"
                ),
                ui.div(
                    create_form_group(
                        label="Diferenciación (d)",
                        control=ui.input_numeric("d_order", "", value=1, min=0, max=3),
                        help_text="Diferenciación no estacional"
                    ),
                    class_="col-md-3"
                ),
                ui.div(
                    create_form_group(
                        label="Orden MA (q)",
                        control=ui.input_numeric("q_order", "", value=1, min=0, max=10),
                        help_text="Media móvil no estacional"
                    ),
                    class_="col-md-3"
                ),
                ui.div(
                    create_form_group(
                        label="Orden AR estacional (P)",
                        control=ui.input_numeric("P_order", "", value=1, min=0, max=5),
                        help_text="AR en rezagos m, 2m, …"
                    ),
                    class_="col-md-3"
                ),
                ui.div(
                    create_form_group(
                        label="Dif. estacional (D)",
                        control=ui.input_numeric("D_order", "", value=1, min=0, max=2),
                        help_text="Diferenciación estacional"
                    ),
                    class_="col-md-3"
                ),
                ui.div(
                    create_form_group(
                        label="Orden MA estacional (Q)",
                        control=ui.input_numeric("Q_order", "", value=1, min=0, max=5),
                        help_text="MA estacional"
                    ),
                    class_="col-md-3"
                ),
                class_="row mb-3"
            )
        
        return ui.div()

    # Navigation event handlers
    @reactive.effect
    @reactive.event(input.next_step)
    def handle_next_step():
        """Handle next step button click"""
        current_state = app_state.get()
        current_step = current_state["current_step"]
        
        # Validate current step before proceeding
        if validate_current_step(current_step, current_state):
            if current_step < len(STEPS) - 1:
                new_state = current_state.copy()
                new_state["current_step"] = current_step + 1
                app_state.set(new_state)
                stepper.current_step = current_step + 1
    
    @reactive.effect
    @reactive.event(input.prev_step)
    def handle_prev_step():
        """Handle previous step button click"""
        current_state = app_state.get()
        current_step = current_state["current_step"]
        
        if current_step > 0:
            new_state = current_state.copy()
            new_state["current_step"] = current_step - 1
            app_state.set(new_state)
            stepper.current_step = current_step - 1
    
    # Execution renders
    @render.ui
    def execution_summary():
        """Show execution configuration summary"""
        state = app_state.get()
        try:
            raw = input.model_type() if hasattr(input, "model_type") else None
        except Exception:
            raw = None
        mt = _effective_model_type_display(raw, state.get("model_type"))
        model_type = mt if mt is not None else "—"
        value_col = state.get("value_column", "N/A")
        auto_select = input.auto_select() if hasattr(input, 'auto_select') else True
        exec_meta = state.get("execution_metadata", {}) or {}
        order_text = exec_meta.get("effective_order")
        parallel_backend = exec_meta.get("parallel_backend")
        
        return ui.div(
            ui.tags.p(f"Modelo: {model_type}"),
            ui.tags.p(f"Columna de datos: {value_col}"),
            ui.tags.p(f"Auto-selección: {'Sí' if auto_select else 'No'}"),
            ui.tags.p(f"Orden efectivo: {order_text}") if order_text else None,
            ui.tags.p(f"Backend paralelo (Spark): {parallel_backend}") if parallel_backend else None,
            class_="text-muted"
        )

    @render.ui
    def spark_parallel_status_ui():
        """Show Spark parallel availability before execution."""
        state = app_state.get()
        try:
            raw = input.model_type() if hasattr(input, "model_type") else None
        except Exception:
            raw = None
        model_type = _effective_model_type_display(raw, state.get("model_type"))
        if model_type not in ["AR", "MA", "ARMA", "ARIMA", "SARIMA"]:
            return ui.div()
        status = tslib_service.get_spark_parallel_status(model_type=model_type)
        badge_class = "status-success" if status.get("available") else "status-warning"
        prefix = "✓" if status.get("available") else "⚠️"
        return ui.div(
            ui.div(f"{prefix} {status.get('message')}", class_=f"status-indicator {badge_class}"),
            class_="mt-2"
        )
    
    @render.ui
    def execution_status_ui():
        """Show execution status"""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div()
        
        return ui.div(
            ui.div("✓ Análisis completado exitosamente", class_="status-indicator status-success"),
            class_="mt-3"
        )
    
    @render.ui
    def execution_log():
        """Show execution log"""
        state = app_state.get()
        log_entries = state.get("execution_log", [])
        
        if not log_entries:
            return ui.div(
                ui.tags.p("El log aparecerá cuando inicies el análisis", class_="text-muted")
            )
        
        return ui.div(
            *[ui.div(f"• {entry}", class_="progress-step") for entry in log_entries],
            class_="progress-list"
        )
    
    # Results renders
    @render.ui
    def model_info_ui():
        """Show model information"""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div(
                ui.tags.p("Ejecuta el análisis primero", class_="text-muted")
            )
        
        model_type = state.get("model_type", "N/A")
        fitted_model = state.get("fitted_model")
        
        if fitted_model and hasattr(fitted_model, 'order'):
            order = fitted_model.order
            if isinstance(order, tuple):
                order_str = f"{order}"
            else:
                order_str = f"({order})"
        else:
            order_str = "N/A"
        
        return ui.div(
            ui.tags.p(f"Tipo de Modelo: {model_type}"),
            ui.tags.p(f"Orden: {order_str}"),
            class_="text-muted"
        )

    @render.ui
    def runtime_warnings_ui():
        """Show Python / Spark / TSLib warnings captured during execution."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div()
        msgs = state.get("runtime_warnings") or []
        if not msgs:
            return ui.div(
                ui.tags.p(
                    "No se registraron avisos del motor en la última ejecución.",
                    class_="text-muted",
                )
            )
        return ui.div(
            ui.tags.p(
                "Mensajes emitidos por librerías (p. ej. estacionariedad, APIs de Spark). "
                "Revisarlos no implica fallo del análisis.",
                class_="text-muted small mb-2",
            ),
            *[
                ui.div(f"⚠ {m}", class_="status-indicator status-warning mb-1")
                for m in msgs
            ],
        )
    
    @render.ui
    def metrics_cards():
        """Render metrics cards (ARIMA: tradicional vs paralelo; otros: lineal vs paralelo)."""

        def _fmt_float_metric(x):
            if x is None:
                return "N/A"
            try:
                return f"{float(x):.2f}"
            except (TypeError, ValueError):
                return "N/A"

        def _norm_order_par(s):
            if not s or s == "N/A":
                return "N/A"
            t = str(s).strip()
            if t.upper().startswith("ARIMA"):
                rest = t[5:].strip()
                return rest if rest else t
            return t

        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div(
                ui.tags.p("Las métricas aparecerán después de ejecutar el análisis", class_="text-muted")
            )

        fitted_model = state.get("fitted_model")
        if not fitted_model:
            return ui.div(ui.tags.p("No hay métricas disponibles", class_="text-muted"))

        metrics_lin = tslib_service.get_model_metrics(fitted_model)
        em = state.get("execution_metadata") or {}
        t_lin = em.get("time_linear_fit_s")
        t_par = em.get("time_parallel_fit_s")
        _mt = state.get("model_type")
        parallel_workflow = state.get("parallel_workflow")

        dual = _mt in ("ARIMA", "SARIMA", "AR", "MA", "ARMA") and parallel_workflow is not None

        if dual:
            metrics_par = tslib_service.get_parallel_model_metrics(parallel_workflow, model_type=_mt)
            lin_label = "Tradicional" if _mt == "ARIMA" else "Lineal"
            legend = ui.div(
                {"class": "metrics-palette-key mb-2"},
                ui.tags.span(lin_label, class_="metrics-palette-swatch metrics-palette-swatch--lineal"),
                ui.tags.span("Paralelo", class_="metrics-palette-swatch metrics-palette-swatch--paralelo"),
            )
            cards = [
                create_dual_route_metric_card(
                    "AIC",
                    "📊",
                    _fmt_float_metric(metrics_lin.get("aic")),
                    _fmt_float_metric(metrics_par.get("aic")),
                ),
                create_dual_route_metric_card(
                    "BIC",
                    "📊",
                    _fmt_float_metric(metrics_lin.get("bic")),
                    _fmt_float_metric(metrics_par.get("bic")),
                ),
                create_dual_route_metric_card(
                    "Orden",
                    "⚙️",
                    str(metrics_lin.get("order", "N/A")),
                    _norm_order_par(metrics_par.get("order")),
                ),
            ]
            return ui.div(legend, ui.div(*cards, class_="metrics-grid"))

        cards = [
            create_metric_card(
                _fmt_float_metric(metrics_lin.get("aic")),
                "AIC",
                "📊",
            ),
            create_metric_card(
                _fmt_float_metric(metrics_lin.get("bic")),
                "BIC",
                "📊",
            ),
            create_metric_card(
                str(metrics_lin.get("order", "N/A")),
                "Orden",
                "⚙️",
            ),
        ]
        if t_lin is not None:
            cards.append(
                create_metric_card(
                    f"{float(t_lin):.3f}",
                    "Tiempo de ajuste (s)",
                    "⏱",
                )
            )

        return ui.div(*cards, class_="metrics-grid")

    @render.ui
    def complexity_metrics_cards():
        """ARIMA: AIC/BIC/order — secuencial (TSLib ventanas) vs paralelo Spark."""
        state = app_state.get()
        if state.get("model_type") != "ARIMA" or not state.get("analysis_complete"):
            return ui.div()

        seq_wf = state.get("sequential_workflow")
        par_wf = state.get("parallel_workflow")
        if seq_wf is None or par_wf is None:
            return ui.div(
                ui.tags.p("Requiere ambos workflows secuencial y paralelo.", class_="text-muted")
            )

        def _fmt(x):
            if x is None:
                return "N/A"
            try:
                return f"{float(x):.2f}"
            except (TypeError, ValueError):
                return "N/A"

        m_seq = tslib_service.get_parallel_arima_metrics(seq_wf)
        m_par = tslib_service.get_parallel_arima_metrics(par_wf)

        def _ord(m):
            o = m.get("order", "N/A")
            t = str(o).strip()
            return t[5:] if t.upper().startswith("ARIMA") else t

        legend = ui.div(
            {"class": "metrics-palette-key mb-2"},
            ui.tags.span("Secuencial", class_="metrics-palette-swatch metrics-palette-swatch--lineal"),
            ui.tags.span("Paralelo", class_="metrics-palette-swatch metrics-palette-swatch--paralelo"),
        )
        cards = [
            create_dual_route_metric_card("AIC", "📊", _fmt(m_seq.get("aic")), _fmt(m_par.get("aic"))),
            create_dual_route_metric_card("BIC", "📊", _fmt(m_seq.get("bic")), _fmt(m_par.get("bic"))),
            create_dual_route_metric_card("Orden", "⚙️", _ord(m_seq), _ord(m_par)),
        ]
        return ui.div(legend, ui.div(*cards, class_="metrics-grid"))

    @render.ui
    def model_error_metrics_cards():
        """MAE / RMSE / MAPE per model (traditional vs parallel for ARIMA)."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div(
                ui.tags.p("Las métricas aparecerán después de ejecutar el análisis", class_="text-muted")
            )

        em = state.get("execution_metadata") or {}
        mt = state.get("model_type")
        err_trad = em.get("error_metrics_traditional") or {}
        err_par = em.get("error_metrics_parallel") or {}

        if mt != "ARIMA":
            return ui.div(
                ui.tags.p("Métricas de error detalladas disponibles para ARIMA.", class_="text-muted")
            )

        def _fmt(v, decimals=4):
            if v is None:
                return "N/A"
            try:
                return f"{float(v):.{decimals}f}"
            except (TypeError, ValueError):
                return "N/A"

        legend = ui.div(
            {"class": "metrics-palette-key mb-2"},
            ui.tags.span("Tradicional", class_="metrics-palette-swatch metrics-palette-swatch--lineal"),
            ui.tags.span("Paralelo", class_="metrics-palette-swatch metrics-palette-swatch--paralelo"),
        )
        cards = [
            create_dual_route_metric_card(
                "MAE",
                "📉",
                _fmt(err_trad.get("mae")),
                _fmt(err_par.get("mae")),
            ),
            create_dual_route_metric_card(
                "RMSE",
                "📉",
                _fmt(err_trad.get("rmse")),
                _fmt(err_par.get("rmse")),
            ),
            create_dual_route_metric_card(
                "MAPE (%)",
                "📉",
                _fmt(err_trad.get("mape"), 2),
                _fmt(err_par.get("mape"), 2),
            ),
        ]
        return ui.div(legend, ui.div(*cards, class_="metrics-grid"))
    
    @render_plotly
    def execution_timing_plot():
        """Bar chart: linear vs parallel wall time + Spark warm-up + task DF distribution."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")
        em = state.get("execution_metadata") or {}
        mt = state.get("model_type")
        t_lin = em.get("time_linear_fit_s")
        t_par = em.get("time_parallel_fit_s")
        st = em.get("spark_timing") or {}

        labels: List[str] = []
        values: List[float] = []
        colors: List[str] = []

        if mt == "ARIMA":
            t_seq = em.get("time_sequential_fit_s")
            t_par_fc = em.get("time_parallel_forecast_s")
            t_par_tot = em.get("time_parallel_total_s")
            if t_seq is not None:
                labels.append("Secuencial: fit (workflow)")
                values.append(float(t_seq))
                colors.append("#c2185b")
            if t_par is not None:
                labels.append("Paralelo: fit (workflow)")
                values.append(float(t_par))
                colors.append("#2A9D8F")
            if t_par_fc is not None:
                labels.append("Paralelo: forecast")
                values.append(float(t_par_fc))
                colors.append("#52b788")
            if t_par_tot is not None:
                labels.append("Paralelo: total (pipeline)")
                values.append(float(t_par_tot))
                colors.append("#1d3557")
            wu = st.get("step01_executor_warmup") or st.get("executor_warmup_s")
            dd = st.get("step06a_spark_task_df_distribute_s") or st.get(
                "tasks_dataframe_distribute_s"
            )
            mp = st.get("step06b_spark_mapInPandas_collect_s")
            if wu is not None:
                labels.append("Spark: warm-up")
                values.append(float(wu))
                colors.append("#6c757d")
            if dd is not None:
                labels.append("Spark: distrib. tareas")
                values.append(float(dd))
                colors.append("#adb5bd")
            if mp is not None:
                labels.append("Spark: mapInPandas")
                values.append(float(mp))
                colors.append("#dee2e6")
        elif mt in ("SARIMA", "AR", "MA", "ARMA"):
            if t_lin is not None:
                labels.append("Lineal (statsmodels, alineado)")
                values.append(float(t_lin))
                colors.append("#e879a8")
            if t_par is not None:
                labels.append("Paralelo (workflow total)")
                values.append(float(t_par))
                colors.append("#2A9D8F")
            wu = st.get("executor_warmup_s")
            dd = st.get("tasks_dataframe_distribute_s")
            if wu is not None:
                labels.append("Spark: warm-up ejecutores")
                values.append(float(wu))
                colors.append("#6c757d")
            if dd is not None:
                labels.append("Spark: distribución DF de tareas")
                values.append(float(dd))
                colors.append("#adb5bd")
        else:
            if t_lin is not None:
                labels.append("Lineal (TSLib)")
                values.append(float(t_lin))
                colors.append("#e879a8")
            if t_par is not None:
                labels.append("Paralelo (Spark)")
                values.append(float(t_par))
                colors.append("#2A9D8F")

        if not values:
            return _plotly_empty_fig("Sin tiempos registrados")

        fig = go.Figure(
            data=[
                go.Bar(
                    x=labels,
                    y=values,
                    marker_color=colors,
                    text=[f"{v:.4f} s" for v in values],
                    textposition="auto",
                )
            ]
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a1a1a",
            plot_bgcolor="#2d2d2d",
            font=dict(color="#ececec", size=11),
            title=dict(text="Tiempos de ejecución (segundos)", x=0.5),
            yaxis=dict(title="s", gridcolor="#444444", rangemode="tozero"),
            xaxis=dict(tickangle=-28),
            margin=dict(l=50, r=24, t=56, b=140),
            dragmode="zoom",
            showlegend=False,
        )
        return fig
    
    @render_plotly
    def forecast_plot():
        """Interactive forecast plot (Plotly: zoom, pan)."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")

        df = uploaded_dataframe.get()
        value_col = state.get("value_column")
        forecast_results = state.get("forecast_results")
        parallel_forecast_results = state.get("parallel_forecast_results")
        mt = state.get("model_type")

        if (
            mt in ("ARIMA", "SARIMA", "AR", "MA", "ARMA")
            and forecast_results
            and parallel_forecast_results
            and _has_forecast_values(forecast_results)
            and _has_forecast_values(parallel_forecast_results)
        ):
            return _figure_arima_lineal_vs_paralelo_plotly()

        if not forecast_results or (df is None and state.get("last_modeling_value_vector") is None):
            return _plotly_empty_fig("No hay pronóstico disponible")

        historical = _historical_series_for_results_plots(state, df, value_col)

        forecast = np.asarray(forecast_results.get("forecast", []), dtype=float).ravel()
        lower = forecast_results.get("lower_bound")
        upper = forecast_results.get("upper_bound")
        n_hist = len(historical)
        n_fore = len(forecast)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(n_hist)),
                y=historical.tolist(),
                mode="lines",
                name="Histórico",
                line=dict(color="#00d4aa", width=1.5),
            )
        )
        fx = list(range(n_hist, n_hist + n_fore))
        lo = np.asarray(lower, dtype=float).ravel() if lower is not None else None
        up = np.asarray(upper, dtype=float).ravel() if upper is not None else None
        if lo is not None and up is not None and len(lo) >= n_fore and len(up) >= n_fore:
            fig.add_trace(
                go.Scatter(
                    x=fx + fx[::-1],
                    y=lo[:n_fore].tolist() + up[:n_fore][::-1].tolist(),
                    fill="toself",
                    fillcolor="rgba(0,153,204,0.2)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="IC 95%",
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=forecast.tolist(),
                mode="lines",
                name="Pronóstico",
                line=dict(color="#0099cc", width=1.5, dash="dash"),
            )
        )
        return _plotly_forecast_layout(fig, "Pronóstico de serie temporal")
    
    @render.ui
    def forecast_table_ui():
        """Render forecast table"""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div(ui.tags.p("Ejecuta el análisis primero", class_="text-muted"))
        
        forecast_results = state.get("forecast_results")
        if not forecast_results:
            return ui.div(ui.tags.p("No hay pronóstico disponible", class_="text-muted"))
        
        forecast = forecast_results.get('forecast', [])
        lower = forecast_results.get('lower_bound')
        upper = forecast_results.get('upper_bound')
        pr = state.get("parallel_forecast_results") or {}
        pfc = pr.get("forecast", [])

        if (
            state.get("model_type") in ("ARIMA", "SARIMA", "AR", "MA", "ARMA")
            and _forecast_seq_len(pfc) > 0
            and _forecast_seq_len(forecast) > 0
        ):
            table_data = []
            n = min(len(forecast), len(pfc))
            for i in range(n):
                table_data.append([
                    f"t+{i+1}",
                    f"{float(forecast[i]):.4f}",
                    f"{float(pfc[i]):.4f}",
                ])
            lin_hdr = (
                "Tradicional (auto_arima)"
                if state.get("model_type") == "ARIMA"
                else "Lineal (statsmodels)"
            )
            headers = ["Paso", lin_hdr, "Paralelo (Spark)"]
            return create_data_table(table_data, headers=headers)

        table_data = []
        for i, val in enumerate(forecast, 1):
            row = [f"t+{i}", f"{val:.4f}"]
            if lower is not None and upper is not None:
                row.extend([f"{lower[i-1]:.4f}", f"{upper[i-1]:.4f}"])
            table_data.append(row)
        
        headers = ["Paso", "Pronóstico"]
        if lower is not None:
            headers.extend(["Límite Inferior", "Límite Superior"])
        
        return create_data_table(table_data, headers=headers)

    @render_plotly
    def forecast_diff_horizon_plot():
        """|lineal − paralelo| por horizonte (ARIMA/SARIMA con ambas rutas), interactivo."""
        state = app_state.get()
        if not state.get("analysis_complete") or state.get("model_type") not in (
            "ARIMA",
            "SARIMA",
            "AR",
            "MA",
            "ARMA",
        ):
            return _plotly_empty_fig("Solo aplica con ARIMA/AR/MA/ARMA y ambas rutas")
        fr = state.get("forecast_results") or {}
        pr = state.get("parallel_forecast_results") or {}
        a = _as_forecast_array(fr)
        b = _as_forecast_array(pr)
        n = min(len(a), len(b))
        if n == 0:
            return _plotly_empty_fig("Sin datos comparables")
        d = np.abs(a[:n] - b[:n])
        x = np.arange(1, n + 1)
        fig = go.Figure(
            data=[
                go.Bar(
                    x=x,
                    y=d,
                    marker=dict(color=_COL_ARIMA_LINEAL, line=dict(color="#444")),
                    name="|L−P|",
                )
            ]
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#1a1a1a",
            plot_bgcolor="#2d2d2d",
            font=dict(color="#ececec"),
            title=dict(text="Diferencia entre pronósticos por paso", x=0.5),
            xaxis=dict(title="Horizonte (t+h)", gridcolor="#444"),
            yaxis=dict(title="|lineal − paralelo|", gridcolor="#444"),
            showlegend=False,
            dragmode="zoom",
            margin=dict(l=50, r=20, t=50, b=40),
        )
        return fig
    
    @render_plotly
    def residuals_plot():
        """Residuals vs time (interactive)."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")
        fitted_model = state.get("fitted_model")
        if not fitted_model or not hasattr(fitted_model, "get_residuals"):
            return _plotly_empty_fig("No hay residuos disponibles")
        residuals = fitted_model.get_residuals()
        return plot_residuals_plotly(np.asarray(residuals, dtype=float))
    
    @render_plotly
    def residuals_acf_plot():
        """ACF of residuals (interactive)."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")
        fitted_model = state.get("fitted_model")
        if not fitted_model or not hasattr(fitted_model, "get_residuals"):
            return _plotly_empty_fig("No hay residuos disponibles")
        residuals = fitted_model.get_residuals()
        try:
            return plot_residual_acf_plotly(np.asarray(residuals, dtype=float))
        except Exception as e:
            return _plotly_empty_fig(f"Error ACF: {e}")

    @render_plotly
    def eval_residual_hist_qq_plot():
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")
        fitted_model = state.get("fitted_model")
        if not fitted_model or not hasattr(fitted_model, "get_residuals"):
            return _plotly_empty_fig("Sin residuos")
        r = fitted_model.get_residuals()
        return plot_residual_hist_qq_plotly(np.asarray(r, dtype=float))

    @render_plotly
    def eval_standardized_residuals_plot():
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")
        fitted_model = state.get("fitted_model")
        if not fitted_model or not hasattr(fitted_model, "get_residuals"):
            return _plotly_empty_fig("Sin residuos")
        r = np.asarray(fitted_model.get_residuals(), dtype=float)
        return plot_standardized_residuals_plotly(r)

    @render.ui
    def linear_model_title():
        """Show linear model title (statsmodels for ARIMA, TSLib for AR/MA/ARMA)."""
        mt = app_state.get().get("model_type")
        if mt == "ARIMA":
            label = "Modelo tradicional (pmdarima auto_arima)"
        elif mt in ("AR", "MA", "ARMA"):
            label = "Modelo lineal (statsmodels)"
        elif mt == "SARIMA":
            label = "Modelo lineal (TSLib SARIMA)"
        else:
            label = "Modelo lineal (TSLib)"
        return ui.tags.h4(label, class_="mb-3")
    
    @render.ui
    def parallel_model_section():
        """Render parallel model section"""
        state = app_state.get()
        model_type = state.get("model_type")
        parallel_workflow = state.get("parallel_workflow")
        
        # Check if parallel model was executed
        if parallel_workflow is None:
            state = app_state.get()
            execution_log = state.get("execution_log", [])
            # Find error messages related to parallel model
            error_messages = [log for log in execution_log if "Error" in log or "error" in log or "⚠" in log]
            
            error_text = "El modelo paralelo no está disponible. Puede que haya ocurrido un error durante la ejecución."
            if error_messages:
                error_text += f"\n\nÚltimos mensajes de error:\n" + "\n".join(error_messages[-3:])  # Show last 3 error messages
            
            return ui.div(
                ui.tags.p(error_text, class_="text-muted"),
                ui.tags.p("Revisa los logs en la consola para más detalles.", class_="text-muted", style="font-size: 0.9em;"),
                class_="mb-4"
            )
        
        return ui.div(
            # Parallel model info
            ui.div(
                ui.tags.h5("Información del modelo paralelo:"),
                ui.output_ui("parallel_model_info_ui"),
                class_="mb-4"
            ),
            # Forecast distance metrics (L vs P); AIC/BIC/orden están en «Métricas de evaluación»
            ui.div(
                ui.tags.h5("Pronósticos (tradicional vs paralelo):"),
                ui.output_ui("parallel_metrics_cards"),
                class_="mb-4"
            ),
            ui.div(
                ui.tags.h5("Pronóstico paralelo (Spark)"),
                ui.tags.p(
                    "Con ARIMA y ambas rutas, el gráfico principal muestra verde = tradicional, rosa = paralelo.",
                    class_="text-muted small mb-2",
                ),
                output_widget("parallel_forecast_plot", height="420px"),
                class_="mb-4"
            ),
            ui.div(
                ui.tags.h5("Detalle tabla paralela"),
                ui.output_ui("parallel_forecast_table_ui"),
                class_="mb-4"
            )
        )
    
    @render.ui
    def parallel_model_info_ui():
        """Show parallel model information"""
        state = app_state.get()
        parallel_workflow = state.get("parallel_workflow")
        model_type = state.get("model_type", "N/A")
        
        if not parallel_workflow:
            return ui.div(ui.tags.p("No hay información disponible", class_="text-muted"))

        # Get metrics
        metrics = tslib_service.get_parallel_model_metrics(parallel_workflow, model_type=model_type)
        order = metrics.get('order', 'N/A')
        backend = metrics.get("backend", "N/A")
        backend_desc = "Spark distribuido." if backend == "spark" else "N/A"
        lines = [
            ui.tags.p(f"Tipo de modelo: {model_type} (paralelo)"),
            ui.tags.p(f"Orden: {order}"),
            ui.tags.p(f"Backend: {backend} — {backend_desc}"),
            ui.tags.p(
                "Tiempos detallados (lineal, paralelo, warm-up Spark, distribución DF): gráfico de barras arriba.",
                class_="small",
            ),
        ]

        return ui.div(*lines, class_="text-muted")
    
    @render.ui
    def parallel_metrics_cards():
        """ARIMA: error metrics for parallel route; other models: workflow metrics."""
        state = app_state.get()
        parallel_workflow = state.get("parallel_workflow")
        model_type = state.get("model_type", "N/A")
        
        if not parallel_workflow:
            return ui.div(ui.tags.p("No hay métricas disponibles", class_="text-muted"))
        
        em = state.get("execution_metadata") or {}
        err_par = em.get("error_metrics_parallel") or {}
        cards = []

        if model_type == "ARIMA" and err_par:
            if err_par.get("mae") is not None:
                cards.append(create_metric_card(f"{float(err_par['mae']):.4f}", "MAE (paralelo)", "📉"))
            if err_par.get("rmse") is not None:
                cards.append(create_metric_card(f"{float(err_par['rmse']):.4f}", "RMSE (paralelo)", "📉"))
            if err_par.get("mape") is not None:
                cards.append(create_metric_card(f"{float(err_par['mape']):.2f}", "MAPE % (paralelo)", "📉"))
            if cards:
                return ui.div(*cards, class_="metrics-grid")
            return ui.div(
                ui.tags.p("Sin métricas de backtest del workflow paralelo.", class_="text-muted")
            )

        metrics = tslib_service.get_parallel_model_metrics(parallel_workflow, model_type=model_type)

        if model_type in ("AR", "MA", "ARMA"):
            comparison = em.get("forecast_comparison") or {}
            if comparison:
                cards.append(
                    create_metric_card(
                        f"{comparison.get('mae_diff', 0):.4f}",
                        "MAE |L−P|",
                        "↔️",
                    )
                )
                cards.append(
                    create_metric_card(
                        f"{comparison.get('rmse_diff', 0):.4f}",
                        "RMSE (L vs P)",
                        "↔️",
                    )
                )
                if comparison.get("mape_diff") is not None:
                    cards.append(
                        create_metric_card(
                            f"{comparison.get('mape_diff', 0):.2f}",
                            "MAPE* dif.",
                            "↔️",
                        )
                    )
            if cards:
                return ui.div(*cards, class_="metrics-grid")

        if metrics.get("order"):
            cards.append(
                create_metric_card(
                    metrics.get("order", "N/A"),
                    "Orden",
                    "⚙️",
                )
            )
        if metrics.get("aic") is not None:
            cards.append(
                create_metric_card(
                    f"{float(metrics['aic']):.2f}",
                    "AIC",
                    "📊",
                )
            )
        if metrics.get("bic") is not None:
            cards.append(
                create_metric_card(
                    f"{float(metrics['bic']):.2f}",
                    "BIC",
                    "📊",
                )
            )
        if metrics.get("mae") is not None:
            cards.append(
                create_metric_card(
                    f"{float(metrics['mae']):.4f}",
                    "MAE",
                    "📊",
                )
            )
        if metrics.get("rmse") is not None:
            cards.append(
                create_metric_card(
                    f"{float(metrics['rmse']):.4f}",
                    "RMSE",
                    "📊",
                )
            )
        if metrics.get("mape") is not None:
            cards.append(
                create_metric_card(
                    f"{float(metrics['mape']):.2f}",
                    "MAPE",
                    "📊",
                )
            )

        if not cards:
            return ui.div(ui.tags.p("No hay métricas disponibles", class_="text-muted"))

        return ui.div(*cards, class_="metrics-grid")
    
    @render_plotly
    def parallel_forecast_plot():
        """Misma vista que el pronóstico principal cuando hay lineal + paralelo (ARIMA), Plotly."""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return _plotly_empty_fig("Ejecuta el análisis primero")

        if (
            state.get("model_type") in ("ARIMA", "SARIMA", "AR", "MA", "ARMA")
            and state.get("forecast_results")
            and state.get("parallel_forecast_results")
            and _has_forecast_values(state.get("forecast_results"))
            and _has_forecast_values(state.get("parallel_forecast_results"))
        ):
            return _figure_arima_lineal_vs_paralelo_plotly()

        df = uploaded_dataframe.get()
        value_col = state.get("value_column")
        parallel_forecast_results = state.get("parallel_forecast_results")

        if not parallel_forecast_results or (df is None and state.get("last_modeling_value_vector") is None):
            return _plotly_empty_fig("No hay pronóstico paralelo disponible")

        historical = _historical_series_for_results_plots(state, df, value_col)
        if np.any(np.isnan(historical)):
            mask = np.isnan(historical)
            indices = np.arange(len(historical))
            if np.any(~mask):
                historical[mask] = np.interp(indices[mask], indices[~mask], historical[~mask])
            else:
                historical = np.zeros_like(historical)

        forecast = np.asarray(parallel_forecast_results.get("forecast", []), dtype=float).ravel()
        lower = parallel_forecast_results.get("lower_bound")
        upper = parallel_forecast_results.get("upper_bound")
        n_hist = len(historical)
        n_f = len(forecast)
        fx = list(range(n_hist, n_hist + n_f))

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(range(n_hist)),
                y=np.asarray(historical, dtype=float).tolist(),
                mode="lines",
                name="Histórico",
                line=dict(color="#00d4aa", width=1.5),
            )
        )
        lo = np.asarray(lower, dtype=float).ravel() if lower is not None else None
        up = np.asarray(upper, dtype=float).ravel() if upper is not None else None
        if lo is not None and up is not None and len(lo) >= n_f and len(up) >= n_f:
            fig.add_trace(
                go.Scatter(
                    x=fx + fx[::-1],
                    y=lo[:n_f].tolist() + up[:n_f][::-1].tolist(),
                    fill="toself",
                    fillcolor="rgba(42,157,143,0.2)",
                    line=dict(color="rgba(0,0,0,0)"),
                    name="IC 95%",
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=forecast.tolist(),
                mode="lines",
                name="Pronóstico paralelo",
                line=dict(color=_COL_ARIMA_PARALELO, width=1.5, dash="dash"),
            )
        )
        return _plotly_forecast_layout(fig, "Pronóstico — ruta paralela")
    
    @render.ui
    def parallel_forecast_table_ui():
        """Render parallel forecast table"""
        state = app_state.get()
        if not state.get("analysis_complete"):
            return ui.div(ui.tags.p("Ejecuta el análisis primero", class_="text-muted"))

        if (
            state.get("model_type") in ("ARIMA", "SARIMA", "AR", "MA", "ARMA")
            and _has_forecast_values(state.get("forecast_results"))
            and _has_forecast_values(state.get("parallel_forecast_results"))
        ):
            return ui.div(
                ui.tags.p(
                    "La tabla comparativa lineal / paralelo / |L−P| está en la sección «Valores del pronóstico» arriba.",
                    class_="text-muted small",
                )
            )
        
        parallel_forecast_results = state.get("parallel_forecast_results")
        if not parallel_forecast_results:
            return ui.div(ui.tags.p("No hay pronóstico paralelo disponible", class_="text-muted"))
        
        forecast = parallel_forecast_results.get('forecast', [])
        lower = parallel_forecast_results.get('lower_bound')
        upper = parallel_forecast_results.get('upper_bound')
        
        # Create table data
        table_data = []
        for i, val in enumerate(forecast, 1):
            row = [f"t+{i}", f"{val:.4f}"]
            if lower is not None and upper is not None:
                row.extend([f"{lower[i-1]:.4f}", f"{upper[i-1]:.4f}"])
            table_data.append(row)
        
        headers = ["Paso", "Pronóstico"]
        if lower is not None:
            headers.extend(["Límite Inferior", "Límite Superior"])
        
        return create_data_table(table_data, headers=headers)
    
    # File upload handler
    @reactive.effect
    @reactive.event(input.file_upload)
    def handle_file_upload():
        """Handle file upload"""
        file_info = input.file_upload()
        if not file_info:
            uploaded_dataframe.set(None)
            new_state = app_state.get().copy()
            new_state["data_loaded"] = False
            new_state["uploaded_data"] = None
            new_state["data_path"] = None
            new_state["chunk_validation_report"] = None
            new_state["last_modeling_value_vector"] = None
            new_state["current_step"] = 0
            new_state["data_validated"] = False
            new_state["validation_report"] = {}
            new_state["exploratory_analysis"] = None
            new_state["analysis_complete"] = False
            stepper.current_step = 0
            app_state.set(new_state)
            return
        
        file_metadata = file_info[0]
        temp_path = file_metadata.get("datapath")
        file_name = file_metadata.get("name", "dataset")
        file_size = file_metadata.get("size")

        if file_size is not None and file_size > MAX_UPLOAD_FILE_BYTES:
            uploaded_dataframe.set(None)
            new_state = app_state.get().copy()
            new_state["data_loaded"] = False
            new_state["uploaded_data"] = None
            app_state.set(new_state)
            limit_mb = MAX_UPLOAD_FILE_BYTES // (1024 * 1024)
            ui.notification_show(
                f"El archivo supera el límite de {limit_mb} MB. Reduce el tamaño o divide los datos.",
                type="error",
                duration=8,
            )
            return

        try:
            if file_name.lower().endswith(".csv"):
                df = pd.read_csv(temp_path)
            elif file_name.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(temp_path)
            else:
                raise ValueError("Formato de archivo no soportado")
        except Exception as exc:
            uploaded_dataframe.set(None)
            new_state = app_state.get().copy()
            new_state["data_loaded"] = False
            new_state["uploaded_data"] = None
            app_state.set(new_state)
            ui.notification_show(
                f"No fue posible cargar el archivo: {exc}",
                type="error",
                duration=5
            )
            return
        
        uploaded_dataframe.set(df)
        
        new_state = app_state.get().copy()
        new_state["data_loaded"] = not df.empty
        new_state["data_source_mode"] = "upload"
        new_state["data_path"] = None
        new_state["chunk_validation_report"] = None
        new_state["last_modeling_value_vector"] = None
        new_state["uploaded_data"] = {
            "filename": file_name,
            "size": file_size,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        }
        # New file: restart wizard at upload step and clear downstream state
        new_state["current_step"] = 0
        new_state["data_validated"] = False
        new_state["validation_report"] = {}
        new_state["exploratory_analysis"] = None
        new_state["analysis_complete"] = False
        stepper.current_step = 0
        app_state.set(new_state)

    @reactive.effect
    @reactive.event(input.data_source_mode)
    def handle_data_source_mode_change():
        """Reset load state when switching between upload and local CSV mode."""
        try:
            mode = input.data_source_mode()
        except Exception:
            return
        new_state = app_state.get().copy()
        if new_state.get("data_source_mode") == mode:
            return
        uploaded_dataframe.set(None)
        new_state["data_source_mode"] = mode
        new_state["data_loaded"] = False
        new_state["data_path"] = None
        new_state["chunk_validation_report"] = None
        new_state["data_validated"] = False
        new_state["validation_report"] = {}
        new_state["exploratory_analysis"] = None
        new_state["analysis_complete"] = False
        new_state["uploaded_data"] = None
        new_state["last_modeling_value_vector"] = None
        app_state.set(new_state)

    def _apply_heavy_csv_sample(raw_path: str) -> None:
        """Shared path for manual scan and browser-picked temp CSV (local_csv mode)."""
        try:
            n_tail = int(input.heavy_modeling_rows())
        except Exception:
            n_tail = 50_000
        n_tail = max(1000, min(n_tail, 5_000_000))
        try:
            info = inspect_csv_path(raw_path)
        except Exception as exc:
            ui.notification_show(
                f"No se pudo leer el CSV: {exc}",
                type="error",
                duration=8,
            )
            return
        sample_df = info["sample_df"]
        uploaded_dataframe.set(sample_df)
        new_state = app_state.get().copy()
        new_state["data_loaded"] = not sample_df.empty
        new_state["data_source_mode"] = "local_csv"
        new_state["data_path"] = info["path"]
        new_state["heavy_modeling_rows"] = n_tail
        new_state["chunk_validation_report"] = None
        new_state["uploaded_data"] = {
            "filename": Path(info["path"]).name,
            "size": info["file_size_bytes"],
            "rows": int(sample_df.shape[0]),
            "row_count_display": f"{int(sample_df.shape[0])} (muestra)",
            "columns": int(sample_df.shape[1]),
        }
        new_state["current_step"] = 0
        new_state["data_validated"] = False
        new_state["validation_report"] = {}
        new_state["exploratory_analysis"] = None
        new_state["analysis_complete"] = False
        new_state["last_modeling_value_vector"] = None
        stepper.current_step = 0
        app_state.set(new_state)
        ui.notification_show(
            "Muestra cargada. Elige columnas; la validación recorrerá el archivo completo por bloques.",
            type="message",
            duration=5,
        )

    @reactive.effect
    @reactive.event(input.heavy_local_file)
    def handle_heavy_local_file():
        """Browser/Finder-picked CSV copied to server temp; same scan as manual path."""
        try:
            mode = input.data_source_mode()
        except Exception:
            return
        if mode != "local_csv":
            return
        file_info = input.heavy_local_file()
        if not file_info:
            return
        meta = file_info[0]
        temp_path = meta.get("datapath")
        file_size = meta.get("size")
        if not temp_path:
            return
        if file_size is not None and file_size > HEAVY_LOCAL_FILE_MAX_BYTES:
            lim_gb = HEAVY_LOCAL_FILE_MAX_BYTES / (1024 * 1024 * 1024)
            ui.notification_show(
                f"El archivo supera ~{lim_gb:.0f} GB en modo selección por navegador. "
                "Usa la ruta absoluta y «Escanear CSV» para leer directo desde disco.",
                type="error",
                duration=10,
            )
            return
        _apply_heavy_csv_sample(temp_path)

    @reactive.effect
    @reactive.event(input.heavy_scan_csv)
    def handle_heavy_scan_csv():
        """Load head sample from a large local CSV path (full scan happens on column validation)."""
        try:
            mode = input.data_source_mode()
        except Exception:
            return
        if mode != "local_csv":
            return
        raw_path = (input.heavy_local_path() or "").strip()
        if not raw_path:
            ui.notification_show(
                "Selecciona un .csv arriba o escribe la ruta absoluta y vuelve a escanear.",
                type="warning",
                duration=4,
            )
            return
        _apply_heavy_csv_sample(raw_path)

    @reactive.effect
    @reactive.event(input.heavy_modeling_rows)
    def handle_heavy_modeling_rows_change():
        """Persist tail window size for local CSV modeling."""
        if not hasattr(input, "heavy_modeling_rows"):
            return
        try:
            n = int(input.heavy_modeling_rows())
        except Exception:
            return
        n = max(1000, min(n, 5_000_000))
        new_state = app_state.get().copy()
        new_state["heavy_modeling_rows"] = n
        app_state.set(new_state)

    def _run_auto_validate_and_maybe_advance(
        df: pd.DataFrame,
        value_col: str,
        date_col: str,
    ) -> None:
        """Validate chosen columns while on step 0; does not change step (use «Siguiente»)."""
        if not value_col or date_col is None:
            return

        df = _sort_dataframe_by_date_column(df, date_col)

        with reactive.isolate():
            base = app_state.get().copy()
            if base.get("current_step", 0) != 0:
                return

        mode = base.get("data_source_mode", "upload")
        path = base.get("data_path")
        chunk_summary: Optional[Dict[str, Any]] = None

        try:
            exploratory = None
            w_exp: list[str] = []

            if mode == "local_csv" and path:
                cr, w_val = run_with_recorded_warnings(
                    lambda: validate_value_column_by_chunks(path, value_col)
                )
                chunk_summary = cr.get("chunk_summary")
                validation_result = {
                    "valid": bool(cr.get("valid", False)),
                    "messages": list(cr.get("messages", [])),
                    "warnings": list(cr.get("warnings", [])),
                    "quality_report": cr.get("quality_report") or {},
                    "length": int(cr.get("length", 0)),
                    "runtime_warnings": list(cr.get("runtime_warnings", [])),
                }
                if validation_result.get("valid"):
                    if pd.api.types.is_numeric_dtype(df[value_col]):
                        data = df[value_col].values
                    else:
                        data = tslib_service.convert_to_numeric(df, value_col).values
                    exploratory, w_exp = run_with_recorded_warnings(
                        lambda: tslib_service.get_exploratory_analysis(
                            data,
                            validation_report=validation_result.get("quality_report", {}),
                        )
                    )
                rw = list(
                    dict.fromkeys(
                        (validation_result.get("runtime_warnings") or []) + w_val + w_exp
                    )
                )
                validation_result["runtime_warnings"] = rw
            else:
                validation_result, w_val = run_with_recorded_warnings(
                    lambda: tslib_service.validate_data(df, value_col)
                )
                w_exp = []
                if validation_result.get("valid"):
                    if pd.api.types.is_numeric_dtype(df[value_col]):
                        data = df[value_col].values
                    else:
                        data = tslib_service.convert_to_numeric(df, value_col).values
                    exploratory, w_exp = run_with_recorded_warnings(
                        lambda: tslib_service.get_exploratory_analysis(
                            data,
                            validation_report=validation_result.get("quality_report", {}),
                        )
                    )
                rw = list(dict.fromkeys(w_val + w_exp))
                validation_result = {**validation_result, "runtime_warnings": rw}
        except Exception as e:
            ui.notification_show(
                f"Error en validación: {str(e)}",
                type="error",
                duration=5,
            )
            return

        new_state = base.copy()
        new_state["value_column"] = value_col
        new_state["date_column"] = None if date_col == "(Ninguna)" else date_col
        new_state["data_validated"] = bool(validation_result["valid"])
        new_state["validation_report"] = validation_result
        new_state["exploratory_analysis"] = exploratory
        if mode == "local_csv" and path:
            new_state["chunk_validation_report"] = chunk_summary
            ud = dict(new_state.get("uploaded_data") or {})
            ln = int(validation_result.get("length") or 0)
            if ln > 0:
                ud["rows"] = ln
                ud["row_count_display"] = f"{ln} (archivo completo)"
            new_state["uploaded_data"] = ud
        else:
            new_state["chunk_validation_report"] = None
        app_state.set(new_state)

    @reactive.effect
    @reactive.event(input.value_column, input.date_column)
    def auto_validate_on_column_inputs():
        """Re-validate when user changes column picks (step 0 only)."""
        df = uploaded_dataframe.get()
        if df is None:
            return
        try:
            vc = input.value_column()
            dc = input.date_column()
        except Exception:
            return
        if not vc or dc is None:
            return
        _run_auto_validate_and_maybe_advance(df, vc, dc)

    # Column selection handler
    @reactive.effect
    @reactive.event(input.value_column)
    def handle_value_column_change():
        """Handle value column selection"""
        if not hasattr(input, 'value_column'):
            return
        
        value_col = input.value_column()
        new_state = app_state.get().copy()
        new_state["value_column"] = value_col
        app_state.set(new_state)
    
    @reactive.effect
    @reactive.event(input.date_column)
    def handle_date_column_change():
        """Handle date column selection"""
        if not hasattr(input, 'date_column'):
            return
        
        date_col = input.date_column()
        new_state = app_state.get().copy()
        new_state["date_column"] = date_col if date_col != "(Ninguna)" else None
        app_state.set(new_state)
    
    # Model type change handler
    @reactive.effect
    @reactive.event(input.model_type)
    def handle_model_type_change():
        """Handle model type change and update state"""
        if not hasattr(input, 'model_type'):
            return
        
        try:
            model_type = input.model_type()
            # Normalize empty selection to None
            if model_type is not None and model_type not in ["", "__none__"]:
                new_state = app_state.get().copy()
                new_state["model_type"] = model_type
                # Clear parallel model results when model type changes
                new_state["parallel_workflow"] = None
                new_state["parallel_forecast_results"] = None
                app_state.set(new_state)
            else:
                # Clear model_type if user selects placeholder
                new_state = app_state.get().copy()
                new_state["model_type"] = None
                new_state["parallel_workflow"] = None
                new_state["parallel_forecast_results"] = None
                app_state.set(new_state)
        except Exception as e:
            # If there's an error getting the value, don't update state
            pass
    
    @reactive.effect
    @reactive.event(input.auto_select)
    def handle_auto_select_change():
        """Handle auto_select switch change and persist in state"""
        if not hasattr(input, 'auto_select'):
            return
        
        try:
            auto_select_value = input.auto_select()
            new_state = app_state.get().copy()
            new_state["auto_select"] = auto_select_value
            app_state.set(new_state)
        except Exception as e:
            # If there's an error getting the value, don't update state
            pass

    # Model execution handler
    @reactive.effect
    @reactive.event(input.start_execution)
    def handle_start_execution():
        """Handle model execution start"""
        df = uploaded_dataframe.get()
        state = app_state.get()
        value_col = state.get("value_column")
        try:
            raw_mt = input.model_type() if hasattr(input, "model_type") else None
        except Exception:
            raw_mt = None
        model_type = _effective_model_type_display(raw_mt, state.get("model_type"))
        
        if df is None or value_col is None:
            ui.notification_show(
                "No hay datos cargados",
                type="error",
                duration=3
            )
            return

        if model_type is None:
            ui.notification_show(
                "Selecciona un tipo de modelo (AR, MA, ARMA, ARIMA o SARIMA) antes de ejecutar.",
                type="warning",
                duration=4,
            )
            return
        
        if not state.get("data_validated"):
            ui.notification_show(
                "Los datos no están validados; vuelve al paso de carga y revisa los mensajes.",
                type="warning",
                duration=3
            )
            return
        
        try:
            validation_bundle = state.get("validation_report") or {}
            quality_report = validation_bundle.get("quality_report") or {}

            # Get data: upload = full column in memory; local_csv = streaming tail from disk
            if state.get("data_source_mode") == "local_csv" and state.get("data_path"):
                n_tail = int(state.get("heavy_modeling_rows") or 50_000)
                data = load_value_column_tail(
                    state["data_path"],
                    value_col,
                    tail_max=n_tail,
                )
                if data.size == 0:
                    raise ValueError(
                        "No hay valores numéricos finitos en la cola del CSV para la columna seleccionada."
                    )
            else:
                df_fit = _sort_dataframe_by_date_column(df, state.get("date_column"))
                if pd.api.types.is_numeric_dtype(df_fit[value_col]):
                    data = df_fit[value_col].values
                else:
                    data = tslib_service.convert_to_numeric(df_fit, value_col).values

            data = np.asarray(data, dtype=float).ravel()
            modeling_vector_for_ui = data.copy()

            # Get model parameters
            auto_select = input.auto_select() if hasattr(input, 'auto_select') else True
            forecast_steps = input.forecast_steps() if hasattr(input, 'forecast_steps') else 10
            include_conf = input.include_confidence() if hasattr(input, 'include_confidence') else True
            
            # Determine order based on model type and auto_select
            if auto_select:
                order = None  # Will be auto-selected
            else:
                if model_type == "AR":
                    p = input.p_order() if hasattr(input, 'p_order') else 1
                    order = (p,)
                elif model_type == "MA":
                    q = input.q_order() if hasattr(input, 'q_order') else 1
                    order = (q,)
                elif model_type == "ARMA":
                    p = input.p_order() if hasattr(input, 'p_order') else 1
                    q = input.q_order() if hasattr(input, 'q_order') else 1
                    order = (p, q)
                elif model_type == "ARIMA":
                    p = input.p_order() if hasattr(input, 'p_order') else 1
                    d = input.d_order() if hasattr(input, 'd_order') else 1
                    q = input.q_order() if hasattr(input, 'q_order') else 1
                    order = (p, d, q)
                elif model_type == "SARIMA":
                    p = input.p_order() if hasattr(input, "p_order") else 1
                    d = input.d_order() if hasattr(input, "d_order") else 1
                    q = input.q_order() if hasattr(input, "q_order") else 1
                    P = input.P_order() if hasattr(input, "P_order") else 1
                    D = input.D_order() if hasattr(input, "D_order") else 1
                    Q = input.Q_order() if hasattr(input, "Q_order") else 1
                    m = input.m_order() if hasattr(input, "m_order") else 12
                    order = (p, d, q, P, D, Q, m)
            
            runtime_msgs: list[str] = []
            sequential_workflow = None
            time_sequential_fit_s = None
            sequential_fit_step_timing: Dict[str, float] = {}
            new_state = state.copy()
            exec_log = [
                "Iniciando análisis...",
                f"Modelo seleccionado: {model_type}",
            ]
            if state.get("data_source_mode") == "local_csv" and state.get("data_path"):
                exec_log.append(
                    f"CSV grande: modelado con las últimas {len(data)} observaciones (cola de «{value_col}»)."
                )
            if model_type == "ARIMA":
                exec_log.append(
                    "Secuencia ARIMA: complejidad secuencial vs paralelo (ventanas) · "
                    "resultados tradicional (auto_arima) vs paralelo Spark."
                )
            elif model_type == "AR":
                exec_log.append(
                    "Secuencia AR: paralelo Spark (ParallelARWorkflow) → lineal statsmodels ARIMA(p,0,0) alineado."
                )
            elif model_type == "MA":
                exec_log.append(
                    "Secuencia MA: paralelo Spark (ParallelMAWorkflow) → lineal statsmodels ARIMA(0,0,q) alineado."
                )
            elif model_type == "ARMA":
                exec_log.append(
                    "Secuencia ARMA: paralelo Spark (ParallelARMAWorkflow) → lineal statsmodels ARIMA(p,0,q) alineado."
                )
            elif model_type == "SARIMA":
                exec_log.append(
                    "Secuencia SARIMA: paralelo Spark (ParallelSARIMAWorkflow) → lineal TSLib SARIMA (mismo orden cuando Spark OK)."
                )
            else:
                exec_log.append("Ajustando modelo...")
            new_state["execution_log"] = exec_log
            new_state["runtime_warnings"] = []
            app_state.set(new_state)

            def _spark_placeholder_order(mt: str, ord_: Optional[Tuple[int, ...]]) -> Tuple[int, ...]:
                if ord_ is not None:
                    return ord_
                if mt in ["AR", "MA"]:
                    return (1,)
                if mt == "ARMA":
                    return (1, 1)
                if mt == "SARIMA":
                    return (1, 1, 1, 1, 1, 1, 12)
                return (1, 1, 1)

            placeholder_order = _spark_placeholder_order(model_type, order)

            if model_type == "SARIMA":
                parallel_workflow = None
                parallel_forecast_results = None
                time_parallel_fit_s = None
                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Ajustando SARIMA paralelo (Spark, ParallelSARIMAWorkflow)..."
                )
                app_state.set(new_state)
                try:
                    t_par0 = time.perf_counter()
                    parallel_workflow, parallel_forecast_results = tslib_service.fit_parallel_model_spark(
                        data=data,
                        model_type=model_type,
                        order=placeholder_order,
                        steps=forecast_steps,
                        validation_report=quality_report,
                    )
                    time_parallel_fit_s = float(time.perf_counter() - t_par0)
                    new_state = app_state.get().copy()
                    backend = getattr(parallel_workflow, "backend_", "desconocido")
                    new_state["execution_log"].append(f"✓ SARIMA paralelo completado (backend: {backend})")
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta paralela Spark (SARIMA): {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                if parallel_forecast_results:
                    runtime_msgs.extend(
                        parallel_forecast_results.get("parallel_runtime_warnings") or []
                    )

                if parallel_workflow is not None and getattr(parallel_workflow, "order_", None) is not None:
                    sm_order = tuple(int(x) for x in parallel_workflow.order_)
                    new_state = app_state.get().copy()
                    p, d, q, P, D, Q, m = sm_order
                    new_state["execution_log"].append(
                        f"Orden lineal alineado con workflow paralelo: SARIMA({p},{d},{q})x({P},{D},{Q})_{m}"
                    )
                    app_state.set(new_state)
                elif order is not None and len(order) == 7:
                    sm_order = tuple(int(x) for x in order)
                else:
                    sm_order = (1, 1, 1, 1, 1, 1, 12)
                    runtime_msgs.append(
                        "SARIMA lineal: orden (1,1,1)x(1,1,1)_12 por defecto (sin orden del workflow ni manual completo)."
                    )

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Ajustando SARIMA lineal (TSLib)...")
                app_state.set(new_state)

                t_lin0 = time.perf_counter()

                def _fit_linear_sarima():
                    if parallel_workflow is not None and getattr(
                        parallel_workflow, "working_data_", None
                    ) is not None:
                        return tslib_service.fit_sarima_aligned_to_parallel_workflow(
                            parallel_workflow
                        )
                    return tslib_service.fit_model(
                        data=np.asarray(data, dtype=float),
                        model_type="SARIMA",
                        order=sm_order,
                        auto_select=False,
                    )

                fitted_model, w_fit = run_with_recorded_warnings(_fit_linear_sarima)
                time_linear_fit_s = float(time.perf_counter() - t_lin0)
                time_statsmodels_fit_s = None
                runtime_msgs.extend(w_fit)

                effective_order = str(getattr(fitted_model, "order", sm_order))
                new_state = app_state.get().copy()
                new_state["execution_log"].append(f"Orden efectivo lineal (TSLib): {effective_order}")
                app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Generando pronóstico (TSLib SARIMA)...")
                app_state.set(new_state)

                forecast_results, w_fc = run_with_recorded_warnings(
                    lambda: tslib_service.get_forecast(
                        model=fitted_model,
                        steps=forecast_steps,
                        return_conf_int=include_conf,
                    )
                )
                runtime_msgs.extend(w_fc)

            elif model_type == "ARIMA":
                from tslib.utils.timing_tracker import TimingTracker

                parallel_workflow = None
                parallel_forecast_results = None
                time_parallel_fit_s = None
                time_parallel_forecast_s = None
                time_parallel_total_s = None
                time_sequential_fit_s = None
                sequential_fit_step_timing = {}
                time_linear_forecast_s = None
                time_linear_total_s = None
                time_linear_fit_s = None
                time_statsmodels_fit_s = None
                parallel_pipeline_timing: Dict[str, float] = {}
                parallel_workflow_step_timing: Dict[str, float] = {}
                linear_pipeline_timing: Dict[str, float] = {}
                linear_fit_step_timing: Dict[str, float] = {}
                arima_run_timing: Dict[str, float] = {}
                forecast_results = None
                fitted_model = None

                arima_run = TimingTracker("arima_completo_app")
                arima_run.start()

                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "ARIMA: tiempos detallados en terminal ([ARIMA-TIMING])..."
                )
                new_state["execution_log"].append(
                    "Paralelo: Spark workflow (ADF/KPSS → ACF/PACF → rejilla → ventanas) + pronóstico..."
                )
                app_state.set(new_state)
                try:
                    with arima_run.step("paralelo_pipeline"):
                        parallel_workflow, parallel_forecast_results = (
                            tslib_service.fit_parallel_model_spark(
                                data=data,
                                model_type=model_type,
                                order=placeholder_order,
                                steps=forecast_steps,
                                validation_report=quality_report,
                            )
                        )
                    parallel_pipeline_timing = dict(
                        getattr(parallel_workflow, "pipeline_timing_", None) or {}
                    )
                    parallel_workflow_step_timing = dict(
                        getattr(parallel_workflow, "workflow_step_timing_", None)
                        or tslib_service.get_workflow_spark_timing(parallel_workflow)
                    )
                    time_parallel_fit_s = parallel_pipeline_timing.get("paralelo_workflow_fit")
                    time_parallel_forecast_s = parallel_pipeline_timing.get(
                        "paralelo_workflow_forecast"
                    )
                    time_parallel_total_s = parallel_pipeline_timing.get("total_s")
                    new_state = app_state.get().copy()
                    backend = getattr(parallel_workflow, "backend_", "desconocido")
                    new_state["execution_log"].append(f"✓ ARIMA paralelo completado (backend: {backend})")
                    if time_parallel_fit_s is not None:
                        new_state["execution_log"].append(
                            f"  ⏱ paralelo fit: {float(time_parallel_fit_s):.3f}s"
                        )
                    if time_parallel_forecast_s is not None:
                        new_state["execution_log"].append(
                            f"  ⏱ paralelo forecast: {float(time_parallel_forecast_s):.3f}s"
                        )
                    if time_parallel_total_s is not None:
                        new_state["execution_log"].append(
                            f"  ⏱ paralelo total (pipeline): {float(time_parallel_total_s):.3f}s"
                        )
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta paralela Spark (ARIMA): {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                if parallel_forecast_results:
                    runtime_msgs.extend(
                        parallel_forecast_results.get("parallel_runtime_warnings") or []
                    )

                parallel_order_str = None
                if parallel_workflow is not None and getattr(parallel_workflow, "order_", None) is not None:
                    po = tuple(int(x) for x in parallel_workflow.order_)
                    parallel_order_str = f"ARIMA{po}"
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(
                        f"Orden seleccionado por workflow paralelo: {parallel_order_str}"
                    )
                    app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Secuencial: TSLib (11 pasos, ventanas) — comparación de complejidad..."
                )
                app_state.set(new_state)

                t_seq0 = time.perf_counter()
                try:
                    with arima_run.step("secuencial_fit"):
                        sequential_workflow = tslib_service.fit_sequential_arima(
                            np.asarray(data, dtype=float),
                            verbose=False,
                            grid_mode="acf_pacf",
                        )
                    time_sequential_fit_s = float(time.perf_counter() - t_seq0)
                    sequential_fit_step_timing = dict(
                        getattr(sequential_workflow, "linear_timing_", None) or {}
                    )
                    new_state = app_state.get().copy()
                    so = getattr(sequential_workflow, "order", None)
                    new_state["execution_log"].append(
                        f"✓ ARIMA secuencial (complejidad): ARIMA{so}"
                    )
                    if time_sequential_fit_s is not None:
                        new_state["execution_log"].append(
                            f"  ⏱ secuencial fit: {float(time_sequential_fit_s):.3f}s"
                        )
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta secuencial (complejidad): {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Tradicional: pmdarima auto_arima (resultados y pronóstico vs paralelo)..."
                )
                app_state.set(new_state)

                def _fit_traditional_arima():
                    fitted = tslib_service.fit_pmdarima_auto_arima_linear(
                        np.asarray(data, dtype=float),
                        parallel_workflow=parallel_workflow,
                    )
                    fc = tslib_service.get_forecast(
                        model=fitted,
                        steps=forecast_steps,
                        return_conf_int=include_conf,
                    )
                    return fitted, fc

                with arima_run.step("tradicional_fit"):
                    fit_out, w_fit = run_with_recorded_warnings(_fit_traditional_arima)
                fitted_model, forecast_results = fit_out
                linear_fit_step_timing = dict(
                    getattr(fitted_model, "linear_timing_", None) or {}
                )
                time_linear_fit_s = linear_fit_step_timing.get("lineal_pmdarima_auto_arima_fit")
                if time_linear_fit_s is None and linear_fit_step_timing.get("total_s") is not None:
                    time_linear_fit_s = linear_fit_step_timing.get("total_s")
                time_statsmodels_fit_s = None
                runtime_msgs.extend(w_fit)

                bounds = getattr(fitted_model, "search_bounds", {}) or {}
                effective_order = str(fitted_model.order)
                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    f"Orden tradicional (auto_arima): ARIMA{effective_order} · "
                    f"max_p={bounds.get('max_p')}, max_q={bounds.get('max_q')}"
                )
                if time_linear_fit_s is not None:
                    new_state["execution_log"].append(
                        f"  ⏱ tradicional fit: {float(time_linear_fit_s):.3f}s"
                    )
                if parallel_order_str and parallel_order_str != f"ARIMA{effective_order}":
                    new_state["execution_log"].append(
                        f"Nota: orden paralelo ({parallel_order_str}) ≠ tradicional (ARIMA{effective_order})."
                    )
                app_state.set(new_state)

                with arima_run.step("tradicional_forecast"):
                    pass
                time_linear_forecast_s = None
                if time_linear_fit_s is not None:
                    time_linear_total_s = float(time_linear_fit_s)
                arima_run_timing = arima_run.finish()
                new_state = app_state.get().copy()
                if time_linear_fit_s is not None:
                    new_state["execution_log"].append(
                        f"  ⏱ tradicional total (fit): {float(time_linear_total_s):.3f}s"
                    )
                if arima_run_timing.get("total_s") is not None:
                    new_state["execution_log"].append(
                        f"  ⏱ ARIMA completo (app): {float(arima_run_timing['total_s']):.3f}s"
                    )
                app_state.set(new_state)

            elif model_type == "AR":
                parallel_workflow = None
                parallel_forecast_results = None
                time_parallel_fit_s = None
                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Ajustando AR paralelo (Spark, ParallelARWorkflow)..."
                )
                app_state.set(new_state)
                try:
                    t_par0 = time.perf_counter()
                    parallel_workflow, parallel_forecast_results = tslib_service.fit_parallel_model_spark(
                        data=data,
                        model_type=model_type,
                        order=placeholder_order,
                        steps=forecast_steps,
                        validation_report=quality_report,
                    )
                    time_parallel_fit_s = float(time.perf_counter() - t_par0)
                    new_state = app_state.get().copy()
                    backend = getattr(parallel_workflow, "backend_", "desconocido")
                    new_state["execution_log"].append(f"✓ AR paralelo completado (backend: {backend})")
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta paralela Spark (AR): {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                if parallel_forecast_results:
                    runtime_msgs.extend(
                        parallel_forecast_results.get("parallel_runtime_warnings") or []
                    )

                if parallel_workflow is not None and getattr(parallel_workflow, "order_", None) is not None:
                    po = parallel_workflow.order_
                    sm_order = (int(po[0]), 0, 0)
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(
                        f"Orden statsmodels alineado: ARIMA{sm_order} (AR clásico sobre serie de trabajo)"
                    )
                    app_state.set(new_state)
                elif order is not None and len(order) >= 1:
                    sm_order = (int(order[0]), 0, 0)
                else:
                    sm_order = (1, 0, 0)
                    runtime_msgs.append(
                        "AR lineal: orden (1,0,0) por defecto (sin orden del workflow ni p manual)."
                    )

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Ajustando AR lineal (statsmodels, ARIMA(p,0,0))...")
                app_state.set(new_state)

                t_lin0 = time.perf_counter()

                def _fit_linear_ar_statsmodels():
                    if parallel_workflow is not None and getattr(
                        parallel_workflow, "working_data_", None
                    ) is not None:
                        return tslib_service.fit_statsmodels_ar_aligned_to_parallel_ar_workflow(
                            parallel_workflow
                        )
                    return tslib_service.fit_statsmodels_arima(
                        np.asarray(data, dtype=float), sm_order
                    )

                fitted_model, w_fit = run_with_recorded_warnings(_fit_linear_ar_statsmodels)
                time_linear_fit_s = float(time.perf_counter() - t_lin0)
                time_statsmodels_fit_s = time_linear_fit_s
                runtime_msgs.extend(w_fit)

                effective_order = str(fitted_model.order)
                new_state = app_state.get().copy()
                new_state["execution_log"].append(f"Orden efectivo lineal (statsmodels): {effective_order}")
                app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Generando pronóstico (statsmodels)...")
                app_state.set(new_state)

                forecast_results, w_fc = run_with_recorded_warnings(
                    lambda: tslib_service.get_forecast(
                        model=fitted_model,
                        steps=forecast_steps,
                        return_conf_int=include_conf,
                    )
                )
                runtime_msgs.extend(w_fc)

            elif model_type == "MA":
                parallel_workflow = None
                parallel_forecast_results = None
                time_parallel_fit_s = None
                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Ajustando MA paralelo (Spark, ParallelMAWorkflow)..."
                )
                app_state.set(new_state)
                try:
                    t_par0 = time.perf_counter()
                    parallel_workflow, parallel_forecast_results = tslib_service.fit_parallel_model_spark(
                        data=data,
                        model_type=model_type,
                        order=placeholder_order,
                        steps=forecast_steps,
                        validation_report=quality_report,
                    )
                    time_parallel_fit_s = float(time.perf_counter() - t_par0)
                    new_state = app_state.get().copy()
                    backend = getattr(parallel_workflow, "backend_", "desconocido")
                    new_state["execution_log"].append(f"✓ MA paralelo completado (backend: {backend})")
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta paralela Spark (MA): {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                if parallel_forecast_results:
                    runtime_msgs.extend(
                        parallel_forecast_results.get("parallel_runtime_warnings") or []
                    )

                if parallel_workflow is not None and getattr(parallel_workflow, "order_", None) is not None:
                    qo = parallel_workflow.order_
                    sm_order = (0, 0, int(qo[0]))
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(
                        f"Orden statsmodels alineado: ARIMA{sm_order} (MA clásico sobre serie de trabajo)"
                    )
                    app_state.set(new_state)
                elif order is not None and len(order) >= 1:
                    sm_order = (0, 0, int(order[0]))
                else:
                    sm_order = (0, 0, 1)
                    runtime_msgs.append(
                        "MA lineal: orden (0,0,1) por defecto (sin orden del workflow ni q manual)."
                    )

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Ajustando MA lineal (statsmodels, ARIMA(0,0,q))...")
                app_state.set(new_state)

                t_lin0 = time.perf_counter()

                def _fit_linear_ma_statsmodels():
                    if parallel_workflow is not None and getattr(
                        parallel_workflow, "working_data_", None
                    ) is not None:
                        return tslib_service.fit_statsmodels_ma_aligned_to_parallel_ma_workflow(
                            parallel_workflow
                        )
                    return tslib_service.fit_statsmodels_arima(
                        np.asarray(data, dtype=float), sm_order
                    )

                fitted_model, w_fit = run_with_recorded_warnings(_fit_linear_ma_statsmodels)
                time_linear_fit_s = float(time.perf_counter() - t_lin0)
                time_statsmodels_fit_s = time_linear_fit_s
                runtime_msgs.extend(w_fit)

                effective_order = str(fitted_model.order)
                new_state = app_state.get().copy()
                new_state["execution_log"].append(f"Orden efectivo lineal (statsmodels): {effective_order}")
                app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Generando pronóstico (statsmodels)...")
                app_state.set(new_state)

                forecast_results, w_fc = run_with_recorded_warnings(
                    lambda: tslib_service.get_forecast(
                        model=fitted_model,
                        steps=forecast_steps,
                        return_conf_int=include_conf,
                    )
                )
                runtime_msgs.extend(w_fc)

            elif model_type == "ARMA":
                parallel_workflow = None
                parallel_forecast_results = None
                time_parallel_fit_s = None
                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Ajustando ARMA paralelo (Spark, ParallelARMAWorkflow)..."
                )
                app_state.set(new_state)
                try:
                    t_par0 = time.perf_counter()
                    parallel_workflow, parallel_forecast_results = tslib_service.fit_parallel_model_spark(
                        data=data,
                        model_type=model_type,
                        order=placeholder_order,
                        steps=forecast_steps,
                        validation_report=quality_report,
                    )
                    time_parallel_fit_s = float(time.perf_counter() - t_par0)
                    new_state = app_state.get().copy()
                    backend = getattr(parallel_workflow, "backend_", "desconocido")
                    new_state["execution_log"].append(f"✓ ARMA paralelo completado (backend: {backend})")
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta paralela Spark (ARMA): {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                if parallel_forecast_results:
                    runtime_msgs.extend(
                        parallel_forecast_results.get("parallel_runtime_warnings") or []
                    )

                if parallel_workflow is not None and getattr(parallel_workflow, "order_", None) is not None:
                    po = parallel_workflow.order_
                    sm_order = (int(po[0]), 0, int(po[1]))
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(
                        f"Orden statsmodels alineado: ARIMA{sm_order} (ARMA sobre serie de trabajo)"
                    )
                    app_state.set(new_state)
                elif order is not None and len(order) >= 2:
                    sm_order = (int(order[0]), 0, int(order[1]))
                else:
                    sm_order = (1, 0, 1)
                    runtime_msgs.append(
                        "ARMA lineal: orden (1,0,1) por defecto (sin orden del workflow ni p,q manual)."
                    )

                new_state = app_state.get().copy()
                new_state["execution_log"].append(
                    "Ajustando ARMA lineal (statsmodels, ARIMA(p,0,q))..."
                )
                app_state.set(new_state)

                t_lin0 = time.perf_counter()

                def _fit_linear_arma_statsmodels():
                    if parallel_workflow is not None and getattr(
                        parallel_workflow, "working_data_", None
                    ) is not None:
                        return tslib_service.fit_statsmodels_arma_aligned_to_parallel_arma_workflow(
                            parallel_workflow
                        )
                    return tslib_service.fit_statsmodels_arima(
                        np.asarray(data, dtype=float), sm_order
                    )

                fitted_model, w_fit = run_with_recorded_warnings(_fit_linear_arma_statsmodels)
                time_linear_fit_s = float(time.perf_counter() - t_lin0)
                time_statsmodels_fit_s = time_linear_fit_s
                runtime_msgs.extend(w_fit)

                effective_order = str(fitted_model.order)
                new_state = app_state.get().copy()
                new_state["execution_log"].append(f"Orden efectivo lineal (statsmodels): {effective_order}")
                app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Generando pronóstico (statsmodels)...")
                app_state.set(new_state)

                forecast_results, w_fc = run_with_recorded_warnings(
                    lambda: tslib_service.get_forecast(
                        model=fitted_model,
                        steps=forecast_steps,
                        return_conf_int=include_conf,
                    )
                )
                runtime_msgs.extend(w_fc)

            else:
                t_lin0 = time.perf_counter()
                fitted_model, w_fit = run_with_recorded_warnings(
                    lambda: tslib_service.fit_model(
                        data=data,
                        model_type=model_type,
                        order=placeholder_order,
                        auto_select=auto_select,
                        validation_report=quality_report,
                    )
                )
                time_linear_fit_s = float(time.perf_counter() - t_lin0)
                runtime_msgs.extend(w_fit)

                time_statsmodels_fit_s = None

                effective_order = None
                if hasattr(fitted_model, "order"):
                    effective_order = str(fitted_model.order)
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"Orden efectivo ajustado: {effective_order}")
                    app_state.set(new_state)

                new_state = app_state.get().copy()
                new_state["execution_log"].append("Generando pronóstico (modelo lineal TSLib)...")
                app_state.set(new_state)

                forecast_results, w_fc = run_with_recorded_warnings(
                    lambda: tslib_service.get_forecast(
                        model=fitted_model,
                        steps=forecast_steps,
                        return_conf_int=include_conf,
                    )
                )
                runtime_msgs.extend(w_fc)

                parallel_workflow = None
                parallel_forecast_results = None
                new_state = app_state.get().copy()
                new_state["execution_log"].append(f"Ajustando modelo paralelo {model_type} (Spark)...")
                app_state.set(new_state)
                time_parallel_fit_s = None
                try:
                    t_par0 = time.perf_counter()
                    parallel_workflow, parallel_forecast_results = tslib_service.fit_parallel_model_spark(
                        data=data,
                        model_type=model_type,
                        order=placeholder_order,
                        steps=forecast_steps,
                        validation_report=quality_report,
                    )
                    time_parallel_fit_s = float(time.perf_counter() - t_par0)
                    new_state = app_state.get().copy()
                    backend = getattr(parallel_workflow, "backend_", "desconocido")
                    new_state["execution_log"].append(f"✓ Modelo paralelo completado (backend: {backend})")
                    app_state.set(new_state)
                except Exception as e:
                    error_msg = f"Ruta paralela Spark no disponible: {type(e).__name__}: {str(e)}"
                    logger.error(error_msg)
                    logger.error(traceback.format_exc())
                    new_state = app_state.get().copy()
                    new_state["execution_log"].append(f"⚠ {error_msg}")
                    app_state.set(new_state)

                if parallel_forecast_results:
                    runtime_msgs.extend(
                        parallel_forecast_results.get("parallel_runtime_warnings") or []
                    )
            runtime_msgs = list(dict.fromkeys(runtime_msgs))

            # Update state with results
            new_state = app_state.get().copy()
            new_state["fitted_model"] = fitted_model
            new_state["forecast_results"] = forecast_results
            new_state["parallel_workflow"] = parallel_workflow
            new_state["sequential_workflow"] = sequential_workflow if model_type == "ARIMA" else None
            new_state["parallel_forecast_results"] = parallel_forecast_results
            new_state["runtime_warnings"] = runtime_msgs
            linear_fc = forecast_results.get("forecast", []) if forecast_results else []
            parallel_fc = parallel_forecast_results.get("forecast", []) if parallel_forecast_results else []
            forecast_comparison = tslib_service.compare_forecasts(linear_fc, parallel_fc)
            spark_timing_meta: Dict[str, Any] = {}
            if parallel_workflow is not None:
                spark_timing_meta = tslib_service.get_workflow_spark_timing(parallel_workflow)
            exec_meta: Dict[str, Any] = {
                "effective_order": effective_order,
                "parallel_backend": getattr(parallel_workflow, "backend_", None) if parallel_workflow else None,
                "forecast_comparison": forecast_comparison,
                "runtime_warnings": runtime_msgs,
                "time_linear_fit_s": time_linear_fit_s,
                "time_parallel_fit_s": time_parallel_fit_s,
                "time_statsmodels_fit_s": time_statsmodels_fit_s,
                "spark_timing": spark_timing_meta,
            }
            if model_type == "ARIMA" and fitted_model is not None:
                exec_meta["linear_backend"] = getattr(fitted_model, "backend_", "pmdarima")
                sb = getattr(fitted_model, "search_bounds", None)
                if sb:
                    exec_meta["linear_search_bounds"] = sb
                if parallel_workflow is not None and getattr(parallel_workflow, "order_", None) is not None:
                    exec_meta["parallel_order"] = tuple(int(x) for x in parallel_workflow.order_)
                if sequential_workflow is not None and getattr(sequential_workflow, "order", None) is not None:
                    exec_meta["sequential_order"] = tuple(int(x) for x in sequential_workflow.order)
                exec_meta["time_sequential_fit_s"] = time_sequential_fit_s
                exec_meta["time_parallel_forecast_s"] = time_parallel_forecast_s
                exec_meta["time_parallel_total_s"] = time_parallel_total_s
                exec_meta["time_linear_forecast_s"] = time_linear_forecast_s
                exec_meta["time_linear_total_s"] = time_linear_total_s
                exec_meta["error_metrics_traditional"] = tslib_service.get_residual_error_metrics(
                    fitted_model
                )
                if parallel_workflow is not None:
                    exec_meta["error_metrics_parallel"] = tslib_service.get_parallel_backtest_metrics(
                        parallel_workflow
                    )
                exec_meta["arima_timing"] = {
                    "parallel_pipeline": parallel_pipeline_timing,
                    "parallel_workflow_steps": parallel_workflow_step_timing,
                    "sequential_fit_steps": sequential_fit_step_timing,
                    "traditional_fit_steps": linear_fit_step_timing,
                    "arima_run_app": arima_run_timing,
                }
            new_state["execution_metadata"] = exec_meta
            new_state["last_modeling_value_vector"] = modeling_vector_for_ui
            new_state["analysis_complete"] = True
            for msg in runtime_msgs:
                new_state["execution_log"].append(f"⚠ Aviso: {msg}")
            new_state["execution_log"].append("✓ Análisis completado")
            app_state.set(new_state)
            
            ui.notification_show(
                "✓ Análisis completado exitosamente",
                type="message",
                duration=3
            )
            
        except Exception as e:
            new_state = app_state.get().copy()
            new_state["execution_log"].append(f"✗ Error: {str(e)}")
            app_state.set(new_state)
            
            ui.notification_show(
                f"Error en ejecución: {str(e)}",
                type="error",
                duration=5
            )
    
    def validate_current_step(step: int, state: dict) -> bool:
        """Validate if current step can proceed to next"""
        if step == 0:  # Upload step
            # Require data loaded, column selected, and validated
            return (state.get("data_loaded", False) and 
                    state.get("value_column") is not None and 
                    state.get("data_validated", False))
        elif step == 1:  # Visualization step
            # Require validated data
            return state.get("data_validated", False)
        elif step == 2:  # Model + Execution step
            # Require analysis complete
            return state.get("analysis_complete", False)
        elif step == 3:  # Results step
            # Require analysis complete
            return state.get("analysis_complete", False)
        return True
    
    # Reactive UI updates based on state
    @reactive.effect
    def update_ui_state():
        """Update UI elements based on app state"""
        state = app_state.get()
        
        # Update step indicators
        if state["data_loaded"]:
            # Show data preview elements
            pass
        
        if state["analysis_complete"]:
            # Show results elements
            pass

# Create the Shiny app
app = App(app_ui, server)

# Run the app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
