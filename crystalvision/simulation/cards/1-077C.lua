-- 1-077C Devout (Wind Backup): When Devout enters the field, choose 1
-- Forward of cost 2 or less from your Break Zone. Play it onto the field.
return {
    on_enter = function(ctx)
        ctx:play_from_break_zone("Forward", 2)
    end,
}
