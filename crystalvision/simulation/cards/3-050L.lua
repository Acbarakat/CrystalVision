-- Aerith (3-050L): If you control a [Category (VII)] Forward, the cost for
-- playing Aerith onto the field is reduced by 1.
-- The Forwards you control cannot be chosen by your opponent's Backup
-- abilities.
return {
    cost_reduction = {
        amount = 1,
        condition = { kind = "Forward", scope = "mine", category = "VII", min = 1 },
    },
    unselectable_by = { { kind = "backup", opponent = true, target_type = "Forward" } },
}
