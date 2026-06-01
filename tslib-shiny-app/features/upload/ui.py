# Upload feature UI components
from shiny import ui

from components.layout import create_card


def render_upload_ui() -> ui.Tag:
    """Render upload step UI components."""
    return create_card(
        title="📁 Carga de Datos",
        subtitle="Sube un archivo CSV",
        content=ui.div(
            ui.output_ui("upload_load_help_ui"),
            ui.output_ui("upload_area_ui"),
            ui.output_ui("column_selection_ui"),
            ui.div(
                ui.tags.h5("Vista Previa"),
                ui.div(
                    ui.output_ui("data_preview_ui"),
                    id="data_preview_container",
                ),
                class_="mt-3",
            ),
        ),
    )
