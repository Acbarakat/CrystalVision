-- Sazh: When Sazh attacks, choose 1 Forward opponent controls. Deal it 1000
-- damage for each point of damage you have received.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(1000 * ctx:controller_damage()) end
    end,
}
