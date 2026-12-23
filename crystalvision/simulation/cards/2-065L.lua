-- Balthier: Whenever one of your Backups enters the field, activate Balthier.
-- 《Dull》: Choose 1 Forward. Deal it 2000 damage.
-- Fires of War 《S》《Wind》: Balthier cannot be chosen by a Summon or an
-- ability this turn and gains First Strike until the end of the turn.
local FORWARD = { kind = "Forward" }

return {
    global_enter = { kind = "Backup" },
    on_enter = function(ctx)
        local balthier = ctx:source()
        if balthier and balthier:is_on_field() then balthier:activate() end
    end,
    activated = {
        dull_source = true,
        condition = function(ctx) return ctx:has_target(FORWARD) end,
        on_resolve = function(ctx)
            local target = ctx:choose_target(FORWARD)
            if target then target:deal_damage(2000) end
        end,
    },
    activated2 = {
        cp_cost = { "Wind" },
        special_discard = true,
        on_resolve = function(ctx)
            local balthier = ctx:source()
            if balthier and balthier:is_on_field() then
                balthier:grant_keyword("Cannot Be Chosen")
                balthier:grant_keyword("First Strike")
            end
        end,
    },
}
