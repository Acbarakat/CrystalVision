-- Dadaluma (4-085H): When Dadaluma is chosen by your opponent's Summons or
-- abilities, choose up to 1 Forward opponent controls. Deal it 4000 damage.
-- BLOCKED (not scripted): When Dadaluma is dealt damage, choose up to 1
-- Forward opponent controls. Deal it 4000 damage. The engine has no "Forward
-- is dealt damage" trigger.
return {
    on_chosen_by_opponent = function(ctx)
        local targets = ctx:choose_targets({ kind = "Forward", scope = "opponent", count = 1, up_to = true })
        if targets[1] then targets[1]:deal_damage(4000) end
    end,
}
