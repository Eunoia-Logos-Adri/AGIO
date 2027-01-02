"""CC0. Audit explicit publication, read and consideration records.

A finite single-run journal ordered by positive integer event IDs. No inference
of reading/understanding when an event is absent. Re-reading is permitted.
"""

def auditar(publicaciones, lecturas, consideraciones):
    """Inputs:
    publications: (publication_event_id, iterable of addressed actor IDs)
    reads: (read_event_id, actor, publication_event_id)
    considerations: (consideration_event_id, actor, publication_event_id, label)
    Returns one record per addressed (publication,actor) pair, preserving IDs.
    Fails on nonexistent/unaddressed reference or out-of-order consideration.
    """
    def event_id(x):
        if type(x) is not int or x<1:raise ValueError("invalid event ID")
    rows={}
    pubs=set()
    for pid,actores in publicaciones:
        event_id(pid)
        if pid in pubs:raise ValueError("duplicate publication ID")
        pubs.add(pid)
        for a in actores:
            k=(pid,a)
            if k in rows:raise ValueError("duplicate addressed pair")
            rows[k]={"lecturas":[],"consideraciones":[]}
    def locate(i,a,pid):
        event_id(i);event_id(pid)
        k=(pid,a)
        if k not in rows or i<=pid:raise ValueError("missing, unaddressed or future publication")
        return rows[k]
    for i,a,pid in lecturas:
        r=locate(i,a,pid)
        if i in r["lecturas"]:raise ValueError("duplicate read record")
        r["lecturas"].append(i)
    for i,a,pid,label in consideraciones:
        r=locate(i,a,pid)
        if not any(j<i for j in r["lecturas"]):raise ValueError("consideration without earlier recorded read")
        if any(j==i for j,_ in r["consideraciones"]):raise ValueError("duplicate consideration record")
        r["consideraciones"].append((i,label))
    for r in rows.values():
        r["estado"]=("CONSIDERACION_REGISTRADA" if r["consideraciones"]
                     else "LECTURA_REGISTRADA" if r["lecturas"]
                     else "SIN_LECTURA_REGISTRADA")
    return rows
