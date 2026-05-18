# Upload feature UI components
from typing import Literal

from shiny import ui

from components.layout import create_card, create_form_group, create_file_upload_area, create_data_table

DataSourceMode = Literal["upload", "local_csv"]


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

    # Single focused upload section
    return create_card(
        title="📁 Carga de Datos",
        subtitle="Sube un archivo mediano o usa un CSV grande por ruta local (validación por bloques)",
        content=ui.div(
            ui.input_radio_buttons(
                "data_source_mode",
                "Modo de carga",
                {
                    "upload": "Subir archivo (CSV/Excel, hasta 500 MB)",
                    "local_csv": "CSV grande — ruta en este equipo (solo .csv)",
                },
                selected=sel,
            ),
            ui.output_ui("heavy_local_path_ui"),
            ui.tags.p(
                "Los archivos con valores faltantes (NaN) en la columna de valores no se procesan; "
                "completa la serie antes de cargar. En modo CSV grande, ACF/PACF usan la muestra del escaneo; "
                "el modelado usa las últimas N filas de la columna de valores.",
                class_="text-muted mb-2",
            ),
            ui.output_ui("upload_area_ui"),
            # Move column selection above preview
            ui.output_ui("column_selection_ui"),
            ui.div(
                ui.tags.h5("Vista Prevía"),
                ui.div(
                    ui.output_ui("data_preview_ui"),
                    id="data_preview_container"
                ),
                class_="mt-3"
            ),
            
        )
    )
