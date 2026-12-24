//! The links table, built from the split's reshaped sitelinks cells as the pipeline
//! builds it from the chunk's `sitelinks` column: genson's normalisation
//! (`process.normalise_sitelinks`: a map of site to {site, title, badges}, decoded to
//! SITELINK_SCHEMA, an empty map or list null) and the explode for partitioning
//! (`partitioning.transforms.prepare_map_record`: rows with a null map dropped, one row
//! per link, the map's key dropped). A row is (entity, site, title, badges), the site
//! being the link's own `site` field (the partition key), in the entities' order and
//! each map's order.
//!
//! Misfits (see terms.rs): a link without a string `site` or `title`, a field other than
//! site, title and badges (dump.EXPECTED_FIELDS: the split's manifest halts on one
//! anyway), badges that are not a list of strings or null, a site that is not a plain
//! path component.

use super::terms::{plain, Cell, Misfit, Table, R};

const SITE: u8 = 1;
const TITLE: u8 = 2;
const BADGES: u8 = 4;

/// A link's parts as they are read, their buffers reused
#[derive(Default)]
struct Link {
    site: Vec<u8>,
    title: Vec<u8>,
    badge: Vec<u8>,
    /// The badges as a column has them (see Column)
    badges: Vec<u8>,
}

/// One link's record ({site, title, badges}) appended to `rows`
fn link(p: &mut Cell, rows: &mut Table, entity: usize, scratch: &mut Vec<u8>, l: &mut Link) -> R {
    let mut seen = 0u8;
    let mut badges = 0;
    l.badges.clear();
    if p.open(b'{', b'}')? {
        return Err("a link without a site and title");
    }
    loop {
        let field = match p.key(scratch)? {
            b"site" => SITE,
            b"title" => TITLE,
            b"badges" => BADGES,
            _ => return Err("a link field other than site, title and badges"),
        };
        if seen & field != 0 {
            return Err("a link field repeated");
        }
        seen |= field;
        match field {
            SITE => {
                l.site.clear();
                p.string_into(&mut l.site)?;
            }
            TITLE => {
                l.title.clear();
                p.string_into(&mut l.title)?;
            }
            _ => match p.peek()? {
                b'n' => {
                    for &c in b"null" {
                        p.eat(c)?;
                    }
                }
                b'[' => {
                    if !p.open(b'[', b']')? {
                        loop {
                            l.badge.clear();
                            p.string_into(&mut l.badge)
                                .map_err(|_| "a badge that is not a string")?;
                            plain(&mut l.badges, &l.badge);
                            badges += 1;
                            if !p.more(b']')? {
                                break;
                            }
                        }
                    }
                }
                _ => return Err("badges that are not a list"),
            },
        }
        if !p.more(b'}')? {
            break;
        }
    }
    if seen & (SITE | TITLE) != SITE | TITLE {
        return Err("a link without a site and title");
    }
    let column = rows.column(&l.site)?;
    column.entities.push(entity as u32);
    plain(&mut column.values, &l.title);
    column.badge_counts.push(badges);
    column.badges.extend_from_slice(&l.badges);
    Ok(())
}

fn sitelinks_cell(rows: &mut Table, entity: usize, cell: &[u8], scratch: &mut Vec<u8>, l: &mut Link) -> R {
    let mut p = Cell::new(cell);
    if !p.open(b'{', b'}')? {
        loop {
            p.key(scratch)?; // the map's key is dropped: the link's own site is its key
            if p.peek()? != b'{' {
                return Err("a link that is not an object");
            }
            link(&mut p, rows, entity, scratch, l)?;
            if !p.more(b'}')? {
                break;
            }
        }
    }
    p.end()
}

/// A chunk's sitelinks cells as the links table's rows, or the first cell that does not fit
pub fn build<'a>(n: usize, cell: impl Fn(usize) -> &'a [u8]) -> Result<Table, Misfit> {
    let mut rows = Table::default();
    let (mut scratch, mut l) = (Vec::new(), Link::default());
    for i in 0..n {
        sitelinks_cell(&mut rows, i, cell(i), &mut scratch, &mut l).map_err(|why| Misfit { row: i, why })?;
    }
    Ok(rows)
}
