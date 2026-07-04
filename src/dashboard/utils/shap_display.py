"""Rendu matplotlib des explications SHAP pour affichage dans Streamlit.

Wrapper fin autour de `shap.plots.waterfall` : ce dernier dessine directement
sur la figure matplotlib courante et ne retourne rien d'exploitable — cette
fonction isole cette figure et la retourne, pour que l'appelant la passe à
`st.pyplot(fig)` plutôt que de dépendre d'un état matplotlib global implicite.
"""

from __future__ import annotations

import matplotlib.figure
import matplotlib.pyplot as plt
import shap


def render_shap_waterfall(
    explanation: shap.Explanation,
    feature_names: list[str],
    max_display: int = 10,
) -> matplotlib.figure.Figure:
    """Construit un waterfall plot SHAP pour une transaction et retourne la figure.

    Args:
        explanation: Explication SHAP d'une **seule** transaction (``.values``
            1-D, de longueur ``len(feature_names)``). Pour extraire une
            instance d'un batch (``.values`` 2-D), construire au préalable
            ``shap.Explanation(values=batch.values[i], base_values=batch.base_values[i],
            data=batch.data[i], feature_names=feature_names)``.
        feature_names: Noms de features, injectés dans l'explication si elle
            n'en porte pas déjà (cas de certains ``KernelExplainer``).
        max_display: Nombre de features affichées individuellement ; les
            suivantes sont agrégées sous "N other features".

    Returns:
        ``matplotlib.figure.Figure`` — ne pas appeler ``plt.show()`` dessus,
        la passer directement à ``st.pyplot(fig)``.

    Example:
        >>> fig = render_shap_waterfall(explanation, FEATURE_COLS)
        >>> st.pyplot(fig, use_container_width=True)
    """
    if explanation.feature_names is None:
        explanation = shap.Explanation(
            values=explanation.values,
            base_values=explanation.base_values,
            data=explanation.data,
            feature_names=feature_names,
        )

    fig = plt.figure(figsize=(9, 5.5))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    plt.tight_layout()
    return fig
