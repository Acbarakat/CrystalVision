-- Phantasmal Harlequin: 《Dull》: Choose 1 [Job (Manikin)] you control. It
-- gains +2000 power until the end of the turn. When it is put from the field
-- into the Break Zone this turn, break all the [Card Name (Phantasmal
-- Harlequin)] you control.
local MANIKIN = { kind = "Character", scope = "mine", job = "Manikin" }

return {
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(MANIKIN) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(MANIKIN)
            if target == nil then return end
            target:gain_power(2000)
            ctx:mark_delayed_break(target)
        end,
    },
    on_delayed_break = function(ctx)
        for _, harlequin in ipairs(ctx:all_matching({ kind = "Character", scope = "mine", name = "Phantasmal Harlequin" })) do
            harlequin:destroy()
        end
    end,
}
