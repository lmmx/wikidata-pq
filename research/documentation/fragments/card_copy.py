# Proposed text only. The checks import these constants into the renderer in memory.
MUL_HELP = "https://www.wikidata.org/wiki/Help:Default_values_for_labels_and_aliases"
COVERAGE_TEXT = {
    "labels": "Of the {any} distinct Q ids with a label row here, {en} ({en_pct}) have one in `en`.",
    "descriptions": "Of the {any} distinct Q ids with a description row here, {en} ({en_pct}) have one in `en`.",
    "aliases": "Of the {any} distinct Q ids with an alias row here, {en} ({en_pct}) have one in `en`.",
    "claims_labels": "Of the {any} distinct Q ids present as bare `ref` values in this lookup, "
    "{en} ({en_pct}) have a row in `en`. This count leaves out unit URIs, property ids "
    "and references with no name in any folder.",
}
MUL_TEXT = {
    "labels": "Another {mul_no_en} ({mul_no_en_pct} of the same total) have a "
    "[default label]({help}) in `mul` and no `en` label. In all, {mul} have one in `mul`.",
    "aliases": "Another {mul_no_en} ({mul_no_en_pct} of the same total) have "
    "rows for [default aliases]({help}) in `mul` and none in `en`. In all, {mul} have a row in `mul`.",
    "claims_labels": "Another {mul_no_en} ({mul_no_en_pct} of the same total) have a "
    "[default label]({help}) in `mul` and no `en` label. In all, {mul} have one in `mul`.",
}
NO_MUL_TEXT = "There is no `mul` folder in this table."
