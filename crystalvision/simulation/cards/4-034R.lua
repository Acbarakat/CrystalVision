-- Cid (WOFF) (4-034R): 《ダル》, put Cid (WOFF) into the Break Zone: Choose 1
-- Monster of cost 2 or less in your Break Zone. Play it onto the field. You can
-- only use this ability during your turn.
-- BLOCKED (not scripted): Cid (WOFF) cannot be broken. The engine only has
-- "cannot be broken this turn" and protection from Summons/abilities, neither
-- of which also covers battle damage for as long as the card is on the field.
return {
    activated = {
        dull_source = true,
        discard_source = true,
        turn_only = true,
        condition = function(ctx) return ctx:has_card({ kind = "Monster", max_cost = 2 }) end,
        on_resolve = function(ctx) ctx:play_from_break_zone("Monster", 2) end,
    },
}
