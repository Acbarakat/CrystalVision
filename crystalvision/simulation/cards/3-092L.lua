-- Prishe (3-092L): Brave
-- When Prishe is put from the field into the Break Zone, you may play 1
-- [Card Name (Prishe)] from your hand onto the field.
-- Nullifying Dropkick 《S》《土》《土》《2》: Choose 1 dull Forward. Break it.
return {
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        ctx:play_from_hand_spec({ name = "Prishe", optional = true })
    end,
    activated = {
        cp_cost = { "Earth", "Earth", "any", "any" },
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", dull = true })
            if target then target:destroy() end
        end,
    },
}
