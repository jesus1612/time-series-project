# Upload feature UI components
from typing import Literal

from shiny import ui

from components.layout import create_card

DataSourceMode = Literal["upload", "local_csv"]

# Demo: hide "Modo de carga" in the UI and behave as upload-only. Input id stays so app.py
# handlers unchanged; set False to show radio + local CSV path UI again.
_UPLOAD_ONLY_DEMO_UI = True


def render_upload_ui(
    *,
    selected_data_source_mode: DataSourceMode = "upload",
) -> ui.Tag:
    """Render upload step UI components.

    ``selected_data_source_mode`` must match ``app_state`` / ``input.data_source_mode`` so
    step re-renders do not reset the radio to upload.
    """
    sel: DataSourceMode = (
        selected_data_source_mode
        if selected_data_source_mode in ("upload", "local_csv")
        else "upload"
    )

    if _UPLOAD_ONLY_DEMO_UI:
        sel = "upload"

    if _UPLOAD_ONLY_DEMO_UI:
        load_mode_control = ui.div(
            ui.input_radio_buttons(
                "data_source_mode",
                "",
                {"upload": "upload"},
                selected="upload",
            ),
            class_="tslib-upload-demo-hide-data-source",
            style="display:none !important;position:absolute;width:0;height:0;overflow:hidden;",
            **{"aria-hidden": "true"},
        )
        card_subtitle = "Sube un archivo CSV"
    else:
        load_mode_control = ui.input_radio_buttons(
            "data_source_mode",
            "Modo de carga",
            {
                "upload": "Subir archivo (CSV/Excel, hasta 500 MB)",
                "local_csv": "CSV grande — ruta en este equipo (solo .csv)",
            },
            selected=sel,
        )
        card_subtitle = (
            "Sube un archivo mediano o usa un CSV grande por ruta local (validación por bloques)"
        )

    return create_card(
        title="📁 Carga de Datos",
        subtitle=card_subtitle,
        content=ui.div(
            load_mode_control,
            ui.output_ui("heavy_local_path_ui"),
            ui.output_ui("upload_load_help_ui"),
            ui.output_ui("upload_area_ui"),
            ui.output_ui("column_selection_ui"),
            ui.div(
                ui.tags.h5("Vista Prevía"),
                ui.div(
                    ui.output_ui("data_preview_ui"),
                    id="data_preview_container",
                ),
                class_="mt-3",
            ),
        ),
    )
