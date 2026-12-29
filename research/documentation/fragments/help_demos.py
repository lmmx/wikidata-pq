"""Opening docstrings are also the first lines of the CLI help."""
import ast
import re
from textwrap import dedent

def populate(pr):
    def module(name, text):
        p = 'demos/' + name + '.py'
        orig = ast.get_docstring(ast.parse(pr.before(p)), clean=False)
        examples = [l.rstrip() for l in orig.splitlines() if l.startswith('    python ')]
        # Source line continuations in one synopsis have already joined its lines.
        examples = [re.sub(' {4,}--', ' --', l) for l in examples]
        if name == 'export_bearers':
            examples.append('    embedding-atlas demos/output/topics.parquet --text text')
        if name == 'news_ids':
            examples = [l.split('    # properties to identify')[0] for l in examples]
        text = dedent(text).strip()
        pr.doc(p, '', text + ('\n\n' + '\n'.join(examples) if examples else ''))

    module('item', """
        Display one subject from a local copy of the Wikidata tables.

        Read `{data}/{table}/{key}/*.parquet`. Take label folders in the
        requested, mul, en order where available. Use these languages for
        names, descriptions and aliases. Look for the requested Wikipedia
        site. A label may be missing even for a subject with statements.

        This is a selection of main values. The language filter can also
        omit statements with null datatype. For a full count start with
        the subject's rows in claims.
    """)
    module('ancestors', """
        Follow father and mother statements from one subject, a generation at a time.

        Look up groups of up to 50 ids. Follow non-deprecated P22 and P25
        links and record each id at its nearest generation. All the matching
        parents can enter the search. The CSV gives the first father and
        mother found per id, the earliest birth and death years read, and
        the starting subject at generation zero.
    """)
    for f, line in [('ancestors', 23), ('divisions', 38)]:
        pr.comments('demos/' + f + '.py', line, line,
                    'Ids per query. Several row groups can contain the same id.')
    module('divisions', """
        Follow a country's P150 statements to its administrative divisions.

        Look up capital (P36), population (P1082), area (P2046) and head of
        government (P6), then the head's party (P102). KM2 lists four area
        conversions. A combined population can draw on several years.

        Omit deprecated statements and exclude an end time as in current().
        Prefer rank before date. A preferred count for 2020 can therefore
        beat a normal one for 2026. This is a choice for the display.
    """)
    pr.doc('demos/divisions.py','current',"""
        From the supplied rows remove those with non-null ended. Keep
        the best remaining rank for each subject and property.

        For one row take the first after sorting by descending point in
        time or, if absent, start time. Dates are strings here. No comparison
        with today. Even a future end time can exclude a statement.
    """)
    module('timeline', """
        Show dated statements for one item and chart its population separately.

        Use the statement's own time, first point in time or first start time.
        For an undated significant event also try its item's point in time,
        start or inception. Filter out deprecated statements. For population
        prefer the best rank on the date.

        Use claims_labels in the available label languages. Looking up only
        the Q id from a unit URI can miss its name. The date display uses
        integer precision and simplifies the calendar. See date and sort_key
        for limits on the spelling of years.
    """)
    pr.doc('demos/timeline.py','date',"""
        Format an ordinary signed four-digit date to day, month or year.

        For negative years show the magnitude and BC. Precision below 9
        gets an approximate year. Read only precision__integer. Slicing
        the original string for months and days assumes a four-digit year.
    """)
    pr.doc('demos/timeline.py','sort_key',"""
        Order ordinary signed four-digit years, then their trailing text.

        Offset the year by 100000, pad to six characters and append the
        text from position five. This need not order very early or very
        late years correctly.
    """)
    module('classes', """
        Find members of a class from non-deprecated statements in the local files.

        Claims are sorted by subject. To find items naming a class as a value,
        first gather subclass links (P279), then look for direct instance links
        (P31) to the root or a class reached below it. Each takes a pass through
        claims. Once we have the members' ids, statistics can let a reader
        skip row groups during lookups.
    """)
    pr.doc('demos/classes.py', 'Local', """
        Read local non-deprecated claims. Choose languages for texts
        from the available label folders in requested, mul, en order.
    """)
    pr.doc('demos/classes.py', 'Local.subclasses', """
        Visit the root and the classes below it breadth first. Keep one
        parent on a shortest path and the depth. Ties can depend on row order.
    """)
    pr.doc('demos/classes.py', 'Local.members', """
        Distinct (id, class) pairs from direct P31 statements to these classes.
    """)
    pr.doc('demos/classes.py', 'Local.wikipedias', """
        Count link rows per supplied id in the local folders selected
        by the wiki name pattern and exclusions. Omit ids with no match.
    """)
    module('algorithms', """
        Explore instances of algorithm (Q8366) and its recorded subclasses.

        Follow the non-deprecated links as in demos/classes.py. A family is
        the first class below the root on one shortest path. Direct instances
        of the root get its own family. An id with several instance statements
        can count towards several families.

        Look up recorded complexity (P3752–P3757), discovery or inception
        (P575, P571), inventors (P61), eponyms (P138) and local Wikipedia
        links. The reports depend on the statements and sites present.
    """)
    module('concepts', """
        Explore instances of mathematical concept (Q24034552) and its recorded subclasses.

        Use the non-deprecated links as in demos/classes.py. Omit members
        with a numeric value statement (P1181). Look at kinds of concept,
        local Wikipedia links, eponyms (P138), dates (P575 or P571), people
        credited (P61), fields of study (P2579) and defining formulas (P2534).
    """)
    module('wikiprojects', """
        Explore the links to a WikiProject, Mathematics (Q8487137) by default.

        Count non-deprecated focus list and maintenance statements (P5008,
        P6104) and distinct subjects. A statement can have an importance
        qualifier (P10714). For the selected project leave out subjects with
        P1181 before looking at shared members and the instance, subclass
        and part relations among the subjects left.
    """)
    module('properties', """
        Compare property use overall and among Q ids with many local Wikipedia links.

        For non-deprecated statements, sum distinct subject counts per file,
        both overall and per property. With sorted parts from one set, each
        file boundary can add at most one extra count to any one total.
        The current default claims plan keeps each subject together.

        Select popular Q ids using link counts in the local site folders
        that pass the wiki filter. Lift divides the share of these subjects
        with a property by its share among subjects with statements.
    """)
    module('news_ids', """
        Find properties classified as identifying news website topics.

        Take P ids (P inclusive to Q exclusive in string order). Look for
        direct, non-deprecated instance statements naming Q105946994 or the
        supplied class. This depends on the classification in these files.

        --ids-only prints the list before the usage count. Otherwise look up
        outlets (P1629), countries, formatter URLs and counts of distinct
        subjects using each selected property.
    """)
    pr.comments('demos/news_ids.py',53,54,
                'Restrict to the P range. Earlier ids can include lexemes.', '    # ')
    module('bearers', """
        Find the subjects bearing any of the requested properties.

        Keep non-deprecated statements. Count distinct bearers overall.
        For kinds and co-occurring properties a subject must have a match in
        the same file. The current default claims plan keeps subjects together.
        For other layouts check the boundaries as in demos/README.md.

        Lift divides the property share among bearers by its share among
        subjects with statements. Use local Wikipedia links for popularity,
        draw the random sample from all bearers and optionally group string
        values by a capture in --pattern.
    """)
    module('export_bearers', """
        Write a Parquet row per retained subject for an embedding viewer.

        Select non-deprecated statements for any of the given properties.
        Include display text, kinds, country, local Wikipedia counts and
        outlets from P1629 or the property itself. n_outlets counts distinct
        matching properties. Two can refer to one outlet.

        Look for kinds, country, --column values and --without statements
        in files where the subject has a match. Check file boundaries on
        other layouts (demos/README.md). For --column use named entity values
        and a column named after the property. Each --not-a root adds a
        subclass search. Exclude recorded instances of the resulting classes.

        For the optional viewer use the emb dependency group.
    """)
    pr.comments('demos/news_topics_core_view.sh',2,2,
                'At least five distinct selected properties, possibly fewer outlets. Run news_topics_export.sh first.')
    pr.comments('demos/formulas_export.sh',2,7,"""
        Export P2534 bearers with fields of study (P2579). Try to leave out
        numbers using P1181 and instances of Q12503, Q49008 and their recorded
        subclasses. These checks depend on the available statements.
        Write demos/output/formulas.parquet. Extra arguments go to export_bearers.py.
    """)
    pr.comments('demos/formulas_export.sh',10,10,'  bash demos/formulas_view.sh')
    pr.comments('demos/properties.sh',2,3, """
        Compare overall property use with the selection by local link counts.
        Write the tables under demos/output/ and show elapsed time in the terminal.
    """)

    for f in ['formulas_view','news_topics_view','news_topics_core_view']:
        pr.comments('demos/' + f + '.sh',1,1,
                    'From the repo root after export, use uv run --frozen --group emb bash demos/' + f + '.sh')
    pr.comments('demos/news_topics_export.sh',7,8,
                '  uv run --frozen --group emb bash demos/news_topics_view.sh')
