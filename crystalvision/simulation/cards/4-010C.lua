-- Black Mage (4-010C): When Black Mage enters the field, choose up to 2
-- Forwards. Deal them 5000 damage.
return {
    on_enter = function(ctx)
        local targets = ctx:choose_targets({ kind = "Forward", count = 2, up_to = true })
        for _, target in ipairs(targets) do target:deal_damage(5000) end
    end,
}
