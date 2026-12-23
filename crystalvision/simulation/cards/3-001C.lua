-- Red Mage (3-001C): When Red Mage enters the field, choose 1 Forward
-- opponent controls. If you control 4 or more [Card Name (Red Mage)], deal it
-- 8000 damage.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target and ctx:count({ scope = "mine", name = "Red Mage" }) >= 4 then
            target:deal_damage(8000)
        end
    end,
}
