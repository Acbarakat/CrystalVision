-- Ninja: First Strike. When Ninja is blocked, deal the blocking Forward 2000
-- damage.
return {
    keywords = { "First Strike" },
    on_blocked = function(ctx)
        local blocker = ctx:blocking_forward()
        if blocker then blocker:deal_damage(2000) end
    end,
}
