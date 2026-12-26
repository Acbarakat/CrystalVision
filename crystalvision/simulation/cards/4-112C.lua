-- Magus (4-112C): When Magus enters the field, choose 1 Forward. Deal it 7000
-- damage. If you control 5 or more [Job (Standard Unit)], deal it 9000 damage
-- instead.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if not target then return end
        local many = ctx:condition({ scope = "mine", job = "Standard Unit", min = 5 })
        target:deal_damage(many and 9000 or 7000)
    end,
}
