-- 1-048C Devout (Ice Backup): 《Dull》, put Devout into the Break Zone:
-- Choose 1 Forward of cost 4 or less from your Break Zone. Play it onto the
-- field. You can only use this ability during your turn.
return {
    activated = {
        dull_source = true,
        discard_source = true,
        condition = function(ctx) return ctx:is_my_turn() end,
        on_resolve = function(ctx)
            ctx:play_from_break_zone("Forward", 4)
        end,
    },
}
