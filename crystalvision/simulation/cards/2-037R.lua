-- Jihl Nabaat: If a Forward you control is dealt damage by a Backup, the
-- damage becomes 0 instead.
return {
    damage_received = { { effect = "zero", target = "forwards", dealer_type = "Backup" } },
}
