-- Locke (4-048L): When Locke enters the field, if you control 2 or more
-- [Category (VI)] Characters other than Locke, your opponent discards 1 card
-- from his/her hand.
-- When Locke deals damage to your opponent, your opponent discards 1 card
-- from his/her hand.
-- Mirage Dive 《S》: Locke cannot be blocked this turn.
return {
    on_enter = function(ctx)
        if ctx:condition({ scope = "mine", category = "VI", exclude_self = true, min = 2 }) then
            ctx:discard_from_hand("opponent", 1)
        end
    end,
    on_damage_opponent = function(ctx) ctx:discard_from_hand("opponent", 1) end,
    activated = {
        special_discard = true,
        on_resolve = function(ctx) ctx:source():grant_keyword("Cannot Be Blocked") end,
    },
}
