-- Kain (cost 3): Haste (printed). 《1》《Dull》: Kain cannot be chosen by your
-- opponent's Summons or abilities until the beginning of your next turn. At
-- the beginning of your next turn's Main Phase 1 and until the end of the
-- same turn, Kain's power will double. You can only use this ability during
-- your turn.
return {
    activated = {
        cp_cost = { "any" },
        dull_source = true,
        turn_only = true,
        on_resolve = function(ctx)
            local kain = ctx:source()
            if kain == nil or not kain:is_on_field() then return end
            -- Your turn now, so it lasts through the opponent's next turn.
            kain:grant_keyword("Cannot Be Chosen By Opponent", "end_of_opponent_turn")
            kain:double_power_next_turn()
        end,
    },
}
