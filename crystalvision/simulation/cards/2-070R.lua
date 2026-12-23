-- Shemhazai, the Whisperer: Each Forward can only be blocked by a Forward
-- with a cost inferior or equal to its own this turn (the Forwards on the
-- field as it resolves; the blocker's cost is checked at block declaration).
return {
    on_play = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
            forward:grant_keyword("Blocked Only By Cost Or Less")
        end
    end,
}
