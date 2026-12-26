-- Bartz (7-059L): When Bartz enters the field, choose up to 2 [Category
-- (V)]Characters. Activate them.
-- Spellblade 《S》: Choose 1 Forward. Deal it 5000 damage.
-- Dual-Wield 《S》: Until the end of the turn, Bartz gains First Srike and
-- Bartz's power becomes 10000.
-- Rapid Fire 《S》: If Bartz used Spellblade and Dual-Wield this turn, until the
-- end of the turn, Bartz gains Haste, Brave and "Bartz can attack 3 times this
-- turn".
local FORWARD = { kind = "Forward" }
local function used(ctx, key)
    local marks = python.as_attrgetter(ctx:source().permanent.once_per_turn_used)
    return marks.get(key) == ctx.game.state.turn
end
return {
    on_enter = function(ctx)
        for _, target in ipairs(ctx:choose_targets({ kind = "Character", category = "V", count = 2, up_to = true })) do
            target:activate()
        end
    end,
    activated = {
        special_discard = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            ctx:mark_once_per_turn("spellblade")
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(5000) end
        end,
    },
    activated2 = {
        special_discard = true,
        on_resolve = function(ctx)
            ctx:mark_once_per_turn("dual-wield")
            local bartz = ctx:source()
            bartz:grant_keyword("First Strike")
            bartz:set_power(10000)
        end,
    },
    activated3 = {
        special_discard = true,
        on_resolve = function(ctx)
            if not (used(ctx, "spellblade") and used(ctx, "dual-wield")) then return end
            local bartz = ctx:source()
            bartz:grant_keyword("Haste")
            bartz:grant_keyword("Brave")
            bartz:set_attack_limit(3)
        end,
    },
}
