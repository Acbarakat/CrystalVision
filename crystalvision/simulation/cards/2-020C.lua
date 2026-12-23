-- Imitation Liegeman: When Imitation Liegeman enters the field, choose 1
-- Forward opponent controls. Deal it 2000 damage. If you control a
-- [Job (Manikin)] other than Imitation Liegeman, deal it 5000 damage instead.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if not target then return end
        local manikins = ctx:all_matching({
            kind = "Character", scope = "mine", job = "Manikin", exclude_self = true,
        })
        target:deal_damage(#manikins > 0 and 5000 or 2000)
    end,
}
