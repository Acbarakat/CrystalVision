-- Beatrix (4-135R): If you control [Card Name (Steiner)], Beatrix gains +1000
-- power.
-- When Beatrix attacks, all the Forwards opponent controls lose 1000 power
-- until the end of the turn.
-- BLOCKED (not scripted): the quoted ability that sentence also grants, "If
-- Beatrix is dealt damage by your opponent's abilities, the damage becomes 0
-- instead." damage_received rows have no condition and no "opponent's" filter.
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Steiner" } },
    on_attack = function(ctx)
        -- Only the Forwards on the field when it triggered (CR 11.12.4.2).
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent", snapshot = true })) do
            forward:gain_power(-1000)
        end
    end,
}
